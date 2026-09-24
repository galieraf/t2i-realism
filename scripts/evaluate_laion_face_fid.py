"""Compare complete generator/modifier groups against a fixed LAION reference."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import importlib.metadata
import json
from pathlib import Path
import tempfile

from prepare_laion_face import atomic_json, sha256_file


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def validate_groups(reference_dir, generated_dir, seed_offset):
    status = json.loads((reference_dir / "download_status.json").read_text())
    if not status["complete"]:
        raise ValueError("Reference download is incomplete.")
    references = read_csv(reference_dir / "metadata.csv")
    reference_by_id = {int(r["base_prompt_id"]): r for r in references}
    if len(reference_by_id) != len(references) or len(references) != status["requested"]:
        raise ValueError("Reference IDs/count are inconsistent.")
    prompts = json.loads((reference_dir / "prompts/prompts_v2.json").read_text())
    expected = {int(p["prompt_id"]): p for p in prompts}
    categories = {p["modifier_name"] for p in prompts}
    groups = defaultdict(dict)
    for row in read_csv(generated_dir / "metadata.csv"):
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
        groups[key][base_id] = image
    models = {key[0] for key in groups}
    if not models:
        raise ValueError("No images for this seed offset.")
    for model in models:
        for category in categories:
            if set(groups[(model, category)]) != set(reference_by_id):
                raise ValueError(f"Incomplete group: {model}/{category}. "
                                 "Every reference needs exactly one generated image.")
    for row in references:
        if sha256_file(reference_dir / row["image_path"]) != row["sha256"]:
            raise ValueError(f"Reference image changed: {row['image_path']}")
    return reference_by_id, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, default=Path("data/laion_face_5k"))
    parser.add_argument("--generated-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed-offset", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    references, groups = validate_groups(args.reference_dir, args.generated_dir, args.seed_offset)
    print(f"Validated {len(references)} references and {len(groups)} complete groups.")
    if args.dry_run:
        return
    import numpy as np
    import torch
    from cleanfid import fid

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (args.output_dir / "scores.csv").exists():
        raise ValueError("Use a new output directory; scores.csv already exists.")
    results = []
    with tempfile.TemporaryDirectory(prefix="laion-fid-") as temporary:
        root = Path(temporary)
        real = root / "real"
        real.mkdir()
        for base_id, row in references.items():
            (real / f"{base_id}.png").symlink_to((args.reference_dir / row["image_path"]).resolve())
        options = {"mode": "clean", "batch_size": args.batch_size,
                   "num_workers": args.workers, "device": torch.device(args.device)}
        for index, ((model, category), images) in enumerate(sorted(groups.items())):
            fake = root / str(index)
            fake.mkdir()
            for base_id, image in images.items():
                (fake / f"{base_id}{image.suffix}").symlink_to(image)
            fid_score = float(fid.compute_fid(str(real), str(fake), **options))
            np.random.seed(42)
            result = {"model": model, "modifier_name": category, "n_real": len(references),
                      "n_generated": len(images),
                      "fid": fid_score,
                      "kid": float(fid.compute_kid(str(real), str(fake), **options))}
            results.append(result)
            print(result, flush=True)
    baselines = {r["model"]: r for r in results if r["modifier_name"] == "none"}
    for result in results:
        result["delta_fid"] = result["fid"] - baselines[result["model"]]["fid"]
        result["delta_kid"] = result["kid"] - baselines[result["model"]]["kid"]
    with (args.output_dir / "scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    atomic_json(args.output_dir / "config.json", {
        "reference_dir": str(args.reference_dir.resolve()),
        "generated_dir": str(args.generated_dir.resolve()),
        "reference_metadata_sha256": sha256_file(args.reference_dir / "metadata.csv"),
        "generated_metadata_sha256": sha256_file(args.generated_dir / "metadata.csv"),
        "seed_offset": args.seed_offset, "mode": "clean", "feature_model": "inception_v3",
        "kid_seed": 42, "clean_fid_version": importlib.metadata.version("clean-fid"),
        "preprocessing": "full RGB images, clean-fid default resizing; no face crop",
    })


if __name__ == "__main__":
    main()
