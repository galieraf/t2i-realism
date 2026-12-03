"""Compare complete generator/modifier groups against a fixed LAION reference."""
from __future__ import annotations

import argparse
from collections import defaultdict
import fcntl
import importlib.metadata
import json
from pathlib import Path
import sys

# Also support the existing importlib-based test/notebook loader.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from laion_face_experiment import (
    DEFAULT_EXPERIMENT, atomic_json, csv_bytes, digest_bytes, directory_lock,
    json_bytes, load_experiment, project_path, read_csv, reference_image,
    sha256_file, validate_generated_rows,
)
from safety_tracking import filter_blocked_groups, safety_snapshot, summarize


def reference_set(reference_dir):
    if (reference_dir / "selection.json").exists():
        selection, references, prompts = load_experiment(reference_dir)
        return references, prompts, Path(selection["source_dataset"]), selection
    # Preserve support for older downloader-based experiments.
    status = json.loads((reference_dir / "download_status.json").read_text())
    if not status["complete"]:
        raise ValueError("Reference download is incomplete.")
    references = read_csv(reference_dir / "metadata.csv")
    if len(references) != status["requested"]:
        raise ValueError("Reference IDs/count are inconsistent.")
    prompts = json.loads((reference_dir / "prompts/prompts_v2.json").read_text())
    return references, prompts, reference_dir, None


def validate_groups(reference_dir, generated_dir, seed_offset):
    references, prompts, source, selection = reference_set(reference_dir)
    reference_by_id = {int(r["base_prompt_id"]): r for r in references}
    if not references or len(reference_by_id) != len(references):
        raise ValueError("Reference IDs/count are inconsistent.")
    expected = {int(p["prompt_id"]): p for p in prompts}
    categories = {p["modifier_name"] for p in prompts}
    if len(expected) != len(prompts) or "none" not in categories:
        raise ValueError("Reference prompts must be unique and include the baseline.")
    counts = defaultdict(set)
    for prompt in prompts:
        base_id, category = int(prompt["base_prompt_id"]), prompt["modifier_name"]
        if base_id not in reference_by_id or category in counts[base_id]:
            raise ValueError("Reference prompts contain duplicate or unknown base/category pairs.")
        counts[base_id].add(category)
    if any(counts[base_id] != categories for base_id in reference_by_id):
        raise ValueError("Reference prompts have incomplete category coverage.")
    rows = read_csv(generated_dir / "metadata.csv")
    run_config = None
    if selection is not None:
        run_config = json.loads((generated_dir / "run_config.json").read_text())
        if (run_config["selection_sha256"] != sha256_file(reference_dir / "selection.json")
                or run_config["prompts_sha256"] != selection["artifact_sha256"]["prompts/prompts_v2.json"]
                or run_config["seed_offset"] != seed_offset):
            raise ValueError("Generated run configuration does not match this selection/seed offset.")
        validate_generated_rows(rows, prompts, run_config["model"], seed_offset)
    groups = defaultdict(dict)
    for row in rows:
        base_id = int(row["base_prompt_id"])
        if int(row["seed"]) != base_id + seed_offset:
            continue
        prompt = expected.get(int(row["prompt_id"]))
        if prompt is None or any(str(row[key]) != str(prompt[key]) for key in (
                "base_prompt_id", "base_prompt", "modifier_name", "modifier_text", "prompt")):
            raise ValueError("Generated metadata does not match this reference's prompts.")
        key = (row["model"], row["modifier_name"])
        if base_id in groups[key]:
            raise ValueError(f"Duplicate generated base ID {base_id} in {key}.")
        image = (generated_dir / row["image_path"]).resolve()
        if not image.is_file():
            raise FileNotFoundError(image)
        if run_config is not None:
            if not image.is_relative_to(generated_dir.resolve()):
                raise ValueError(f"Generated image escapes output directory: {image}")
            from PIL import Image
            with Image.open(image) as saved:
                saved.verify()
            with Image.open(image) as saved:
                if saved.size != (run_config["width"], run_config["height"]):
                    raise ValueError(f"Generated image has incorrect dimensions: {image}")
        groups[key][base_id] = image
    models = {key[0] for key in groups}
    if not models:
        raise ValueError("No images for this seed offset.")
    for model in models:
        for category in categories:
            if set(groups[(model, category)]) != set(reference_by_id):
                raise ValueError(f"Incomplete group: {model}/{category}. "
                                 "Every reference needs exactly one generated image.")
    for row in references if selection is None else []:
        if sha256_file(source / row["image_path"]) != row["sha256"]:
            raise ValueError(f"Reference image changed: {row['image_path']}")
    return reference_by_id, groups


def frechet_distance(mu_real, cov_real, mu_fake, cov_fake):
    """Standard FID, using the sqrtm API available in both old and new SciPy."""
    import numpy as np
    from scipy.linalg import sqrtm

    product_root = sqrtm(cov_real @ cov_fake)
    if not np.isfinite(product_root).all():
        offset = np.eye(cov_real.shape[0]) * 1e-6
        product_root = sqrtm((cov_real + offset) @ (cov_fake + offset))
    # The product need not be symmetric; roundoff can create imaginary components.
    product_root = product_root.real
    delta = mu_real - mu_fake
    return float(delta @ delta + np.trace(cov_real) + np.trace(cov_fake) - 2 * np.trace(product_root))


def cached_features(paths, hashes, protocol, cache_dir, extract):
    import numpy as np

    key = digest_bytes(json_bytes({"images": hashes, "protocol": protocol}))
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{key}.npy"
    # Shared reference features may be requested by several independent model jobs.
    with (cache_dir / f"{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            features = np.load(target, allow_pickle=False)
        else:
            features = extract(paths)
            if features.ndim != 2 or features.shape[0] != len(paths) or not np.isfinite(features).all():
                raise ValueError("Invalid Inception features.")
            temporary = target.with_suffix(".npy.tmp")
            with temporary.open("wb") as file:
                np.save(file, features, allow_pickle=False)
            temporary.replace(target)
    if features.ndim != 2 or features.shape[0] != len(paths) or not np.isfinite(features).all():
        raise ValueError(f"Invalid feature cache: {target}")
    return features


def evaluate(args):
    args.reference_dir = project_path(args.reference_dir)
    args.generated_dir = project_path(args.generated_dir)
    args.output_dir = project_path(args.output_dir)
    references, groups = validate_groups(args.reference_dir, args.generated_dir, args.seed_offset)
    print(f"Validated {len(references)} references and {len(groups)} complete groups.", flush=True)
    safety_rows = [row for row in read_csv(args.generated_dir / "metadata.csv")
                   if int(row["seed"]) == int(row["base_prompt_id"]) + args.seed_offset]
    safety = safety_snapshot(args.generated_dir, safety_rows)
    peer_dirs = sorted({project_path(path).resolve() for path in args.safety_peer_dir}
                       - {args.generated_dir.resolve()})
    for peer in peer_dirs:
        peer_refs, _ = validate_groups(args.reference_dir, peer, args.seed_offset)
        if set(peer_refs) != set(references):
            raise ValueError("Safety peer uses a different reference set.")
        peer_rows = [row for row in read_csv(peer / "metadata.csv")
                     if int(row["seed"]) == int(row["base_prompt_id"]) + args.seed_offset]
        safety.extend(safety_snapshot(peer, peer_rows))
    n_original = len(references)
    references, groups, excluded = filter_blocked_groups(references, groups, safety)
    print(f"Safety filtering: excluded {len(excluded)} whole caption groups; "
          f"retained {len(references)}/{n_original} references in every category.", flush=True)
    if len(references) < 2:
        raise ValueError("FID/KID need at least two images in each group after safety filtering.")
    if args.dry_run:
        return
    import numpy as np
    import torch
    from cleanfid import fid
    from cleanfid.features import build_feature_extractor

    versions = {name: importlib.metadata.version(name)
                for name in ("clean-fid", "torch", "torchvision", "Pillow", "numpy", "scipy")}
    protocol = {"mode": "clean", "feature_model": "inception_v3", "versions": versions,
                "batch_size": args.batch_size, "device": args.device}
    selection_file = args.reference_dir / "selection.json"
    source = Path(json.loads(selection_file.read_text())["source_dataset"]) if selection_file.exists() else args.reference_dir
    ids = sorted(references)
    real_paths = [str(reference_image(source, references[base_id])) for base_id in ids]
    real_hashes = [references[base_id]["sha256"] for base_id in ids]
    fake_hashes = {key: [sha256_file(images[base_id]) for base_id in ids] for key, images in groups.items()}
    config = {
        "reference_dir": str(args.reference_dir.resolve()),
        "generated_dir": str(args.generated_dir.resolve()),
        "reference_metadata_sha256": sha256_file(args.reference_dir / "metadata.csv"),
        "generated_metadata_sha256": sha256_file(args.generated_dir / "metadata.csv"),
        "selection_sha256": sha256_file(selection_file) if selection_file.exists() else None,
        "generated_run_config_sha256": sha256_file(args.generated_dir / "run_config.json")
            if (args.generated_dir / "run_config.json").exists() else None,
        "generated_image_hashes": {f"{model}/{category}": values for (model, category), values in fake_hashes.items()},
        "protocol": protocol, "seed_offset": args.seed_offset, "kid_seed": args.kid_seed,
        "kid_subsets": args.kid_subsets, "kid_subset_size": min(args.kid_subset_size, len(ids)),
        "preprocessing": "full RGB images; clean-fid PIL bicubic resize to 299x299; no face crop",
        "fid_calculation": "standard Frechet distance; scipy.linalg.sqrtm without deprecated disp argument",
        "safety_filter": "Exclude every variant and its real reference if any variant is blocked or legacy-black.",
        "safety_snapshot_sha256": digest_bytes(json_bytes(safety)),
        "safety_peer_dirs": [str(path) for path in peer_dirs],
        "safety_counts": summarize(safety),
        "n_reference_before_filter": n_original,
        "excluded_base_prompt_ids": [row["base_prompt_id"] for row in excluded],
        "retained_base_prompt_ids": ids,
    }
    cache_dir = project_path(args.cache_dir) if args.cache_dir else args.reference_dir / ".cache/clean_fid"
    with directory_lock(args.output_dir, ".fid.lock"):
        config_path = args.output_dir / "config.json"
        if config_path.exists():
            if json.loads(config_path.read_text()) != config:
                raise ValueError("FID settings/images changed; use a new --output-dir.")
        elif (args.output_dir / "scores.csv").exists():
            raise ValueError("Existing scores have no configuration; use a new --output-dir.")
        else:
            atomic_json(config_path, config)
        # Preserve the exclusion audit even if a later GPU/metric computation is interrupted.
        atomic_json(args.output_dir / "excluded_groups.json", excluded)
        extractor = None

        def extract(paths):
            nonlocal extractor
            if extractor is None:
                extractor = build_feature_extractor("clean", torch.device(args.device), use_dataparallel=False)
            return fid.get_files_features(paths, model=extractor, mode="clean", batch_size=args.batch_size,
                                          num_workers=args.workers, device=torch.device(args.device))

        real_features = cached_features(real_paths, real_hashes, protocol, cache_dir, extract)
        real_mu, real_cov = np.mean(real_features, axis=0), np.cov(real_features, rowvar=False)
        results = []
        for (model, category), images in sorted(groups.items()):
            paths = [str(images[base_id]) for base_id in ids]
            features = cached_features(paths, fake_hashes[(model, category)], protocol, cache_dir, extract)
            score = frechet_distance(real_mu, real_cov, np.mean(features, axis=0), np.cov(features, rowvar=False))
            # Keep the same subset sampling protocol for every modifier.
            state = np.random.get_state()
            try:
                np.random.seed(args.kid_seed)
                kid = float(fid.kernel_distance(real_features, features, num_subsets=args.kid_subsets,
                                                max_subset_size=args.kid_subset_size))
            finally:
                np.random.set_state(state)
            if not np.isfinite([score, kid]).all():
                raise ValueError(f"Non-finite scores for {model}/{category}")
            result = {"model": model, "modifier_name": category, "n_real": len(ids),
                      "n_generated": len(images), "fid": score, "kid": kid,
                      "n_reference_before_filter": n_original, "n_excluded_groups": len(excluded)}
            results.append(result)
            print(result, flush=True)
        baselines = {r["model"]: r for r in results if r["modifier_name"] == "none"}
        for result in results:
            result["delta_fid"] = result["fid"] - baselines[result["model"]]["fid"]
            result["delta_kid"] = result["kid"] - baselines[result["model"]]["kid"]
        temporary = args.output_dir / "scores.csv.tmp"
        temporary.write_bytes(csv_bytes(results))
        temporary.replace(args.output_dir / "scores.csv")
        print(f"Saved: {args.output_dir / 'scores.csv'}", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--generated-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed-offset", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache-dir", type=Path, help="Shared feature cache; default: reference-dir/.cache/clean_fid")
    parser.add_argument("--safety-peer-dir", type=Path, action="append", default=[],
                        help="Also exclude blocked groups from this complete model run; repeat for a common model comparison set.")
    parser.add_argument("--kid-seed", type=int, default=42)
    parser.add_argument("--kid-subsets", type=int, default=100)
    parser.add_argument("--kid-subset-size", type=int, default=1000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.workers < 0 or args.kid_subsets < 1 or args.kid_subset_size < 2:
        parser.error("batch size/subsets must be positive, workers nonnegative, and KID subset size >= 2")
    if args.seed_offset < 0 or not 0 <= args.kid_seed < 2**32:
        parser.error("seed offset must be nonnegative and KID seed in [0, 2**32)")
    return args


def main():
    evaluate(parse_args())


if __name__ == "__main__":
    main()
