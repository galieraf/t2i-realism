"""Read-only image inventory for the frozen LAION-Face k-NN evaluation."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

from laion_face_experiment import (
    digest_bytes, json_bytes, load_experiment, read_csv, reference_image,
    sha256_file, validate_generated_rows,
)

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def discover_generated_dirs(root):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Generated root does not exist: {root}")
    directories = sorted(path for path in root.iterdir() if path.is_dir()
                         and any((path / name).exists() for name in ("metadata.csv", "run_config.json")))
    if not directories:
        raise ValueError(f"No generated run manifests found in {root}.")
    return directories


def validate_destinations(reference_dir, generated_dirs, destinations):
    """Prevent output/cache/weight writes anywhere inside the input datasets."""
    selection = json.loads((Path(reference_dir) / "selection.json").read_text())
    protected = [Path(reference_dir).resolve(), Path(selection["source_dataset"]).resolve()]
    protected.extend(Path(path).resolve() for path in generated_dirs)
    for destination in destinations:
        destination = Path(destination).resolve()
        if any(destination == path or destination.is_relative_to(path) for path in protected):
            raise ValueError(f"Evaluation destination overlaps an input dataset: {destination}")


def _decode(path, size=None):
    from PIL import Image

    with Image.open(path) as image:
        image.load()
        if size is not None and image.size != size:
            raise ValueError(f"Expected dimensions {size}, found {image.size}.")


def load_inputs(reference_dir, generated_dirs, expected_count=1000):
    """Validate content and correspondence, retaining recoverable generated gaps.

    Missing metadata rows, absent files and unreadable generated files enter the
    exclusion audit. Metadata contradictions/duplicates and any real corruption
    are fatal. No input files, flags, images or manifests are written.
    """
    reference_dir = Path(reference_dir).resolve()
    directories = [Path(path).resolve() for path in generated_dirs]
    if not directories or len(set(directories)) != len(directories):
        raise ValueError("Generated run directories must be nonempty and distinct.")
    if len({path.name for path in directories}) != len(directories):
        raise ValueError("Generated run folder names must be unique (run labels).")
    selection, references, prompts = load_experiment(reference_dir)
    if len(references) != expected_count:
        raise ValueError(f"Expected {expected_count} real images; found {len(references)}.")
    reference_by_id = {int(row["base_prompt_id"]): row for row in references}
    prompt_by_id = {int(row["prompt_id"]): row for row in prompts}
    categories = sorted({row["modifier_name"] for row in prompts})
    if len(prompt_by_id) != len(prompts) or "none" not in categories:
        raise ValueError("Prompts must be unique and include the 'none' baseline.")
    planned = {(int(row["base_prompt_id"]), row["modifier_name"]) for row in prompts}
    if (len(planned) != len(prompts)
            or planned != {(identity, category) for identity in reference_by_id for category in categories}):
        raise ValueError("Frozen prompts must cover every real ID and modifier exactly once.")
    source = Path(selection["source_dataset"])
    real_manifest = []
    hashes = defaultdict(list)
    for row in sorted(references, key=lambda row: int(row["base_prompt_id"])):
        path = reference_image(source, row)
        _decode(path)
        item = {"real_id": row["sample_id"], "sample_id": row["sample_id"],
                "base_prompt_id": int(row["base_prompt_id"]), "caption": row["caption"],
                "image_path": str(path), "sha256": row["sha256"]}
        real_manifest.append(item)
        hashes[item["sha256"]].append({"collection": "real", "base_prompt_id": item["base_prompt_id"]})
    reference_id = digest_bytes(json_bytes(real_manifest))
    conditions, runs, excluded, unlisted = [], [], [], []
    for directory in sorted(directories):
        config_path, metadata_path = directory / "run_config.json", directory / "metadata.csv"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if (config["selection_sha256"] != sha256_file(reference_dir / "selection.json")
                or config["prompts_sha256"] != selection["artifact_sha256"]["prompts/prompts_v2.json"]
                or ("splits_sha256" in config and config["splits_sha256"]
                    != selection["artifact_sha256"]["prompts/prompt_splits_v2.json"])):
            raise ValueError(f"Run uses a different reference selection or prompts: {directory}")
        rows = read_csv(metadata_path)
        validate_generated_rows(rows, prompts, config["model"], int(config["seed_offset"]))
        if len({row["image_path"] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate generated paths: {directory}")
        by_prompt = {int(row["prompt_id"]): row for row in rows}
        tokens = defaultdict(list)
        tokens_path = directory / "token_lengths.csv"
        if tokens_path.is_file():
            for token in read_csv(tokens_path):
                prompt = prompt_by_id.get(int(token["prompt_id"]))
                if (prompt is None or token["sample_id"] != prompt["sample_id"]
                        or token["modifier_name"] != prompt["modifier_name"]):
                    raise ValueError(f"Tokenizer audit contradicts frozen prompts: {directory}")
                tokens[int(token["prompt_id"])].append(token)
        safety_path = directory / "safety_flags.csv"
        flags = {}
        if safety_path.is_file():
            for flag in read_csv(safety_path):
                if flag["image_path"] in flags:
                    raise ValueError(f"Duplicate safety flag: {directory}/{flag['image_path']}")
                flags[flag["image_path"]] = flag
        run = {"run": directory.name, "directory": str(directory), "generation_config": config,
               "metadata_sha256": sha256_file(metadata_path), "run_config_sha256": sha256_file(config_path),
               "token_audit_sha256": sha256_file(tokens_path) if tokens_path.is_file() else None,
               "safety_flags_sha256": sha256_file(safety_path) if safety_path.is_file() else None}
        runs.append(run)
        groups = {}
        for category in categories:
            condition = {"condition": f"{directory.name}/{category}", "run": directory.name,
                         "generator": config.get("generator", directory.name), "model": config["model"],
                         "modifier": category, "is_baseline": category == "none",
                         "baseline_condition": f"{directory.name}/none", "reference_id": reference_id,
                         "n_expected": len(real_manifest), "images": []}
            conditions.append(condition)
            groups[category] = condition
        for prompt_id, prompt in sorted(prompt_by_id.items()):
            identity = int(prompt["base_prompt_id"])
            reference = reference_by_id[identity]
            category = prompt["modifier_name"]
            row = by_prompt.get(prompt_id)
            seed = identity + int(config["seed_offset"])
            relative = row["image_path"] if row else f"images/p{prompt_id:04d}_s{seed:04d}.png"
            path = (directory / relative).resolve()
            if not path.is_relative_to(directory):
                raise ValueError(f"Generated image escapes run directory: {path}")
            item = {"condition": groups[category]["condition"], "run": directory.name,
                    "generator": groups[category]["generator"], "model": config["model"],
                    "modifier": category, "modifier_text": prompt["modifier_text"],
                    "is_baseline": category == "none", "real_id": reference["sample_id"],
                    "sample_id": reference["sample_id"], "base_prompt_id": identity,
                    "prompt_id": prompt_id, "generation_seed": seed,
                    "caption": reference["caption"], "prompt": prompt["prompt"],
                    "image_path": str(path),
                    "real_image_path": str(reference_image(source, reference)),
                    "tokenizer_audit": tokens[prompt_id]}
            reason = None
            if row is None:
                reason = "missing_metadata_row"
            elif not path.is_file():
                reason = "missing_file"
            else:
                try:
                    _decode(path, (int(config["width"]), int(config["height"])))
                except (OSError, ValueError, SyntaxError) as error:
                    reason = f"invalid_image: {error}"
            if reason:
                excluded.append({**item, "reason": reason})
                continue
            item["sha256"] = sha256_file(path)
            flag = flags.get(relative, {})
            item["safety_status"] = flag.get("status", "unrecorded")
            item["safety_hash_matches"] = (flag.get("image_sha256") == item["sha256"]
                                            if flag.get("image_sha256") else None)
            groups[category]["images"].append(item)
            hashes[item["sha256"]].append({"collection": item["condition"], "base_prompt_id": identity})
        listed = {row["image_path"] for row in rows}
        image_dir = directory / "images"
        if image_dir.is_dir():
            for path in sorted(image_dir.rglob("*")):
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                    if path.relative_to(directory).as_posix() not in listed:
                        unlisted.append({"run": directory.name, "image_path": str(path.resolve()),
                                         "reason": "unlisted_image_not_evaluated"})
    for condition in conditions:
        condition["images"].sort(key=lambda row: row["base_prompt_id"])
        condition["excluded"] = [row for row in excluded if row["condition"] == condition["condition"]]
    return {"reference_dir": str(reference_dir), "selection_sha256": sha256_file(reference_dir / "selection.json"),
            "reference_id": reference_id, "references": real_manifest, "runs": runs, "conditions": conditions,
            "audit": {"excluded_images": excluded, "unlisted_images": unlisted,
                      "exact_content_duplicates": [{"sha256": digest, "occurrences": occurrences}
                                                   for digest, occurrences in sorted(hashes.items())
                                                   if len(occurrences) > 1],
                      "image_policy": "read-only; retain content duplicates, truncated prompts and safety flags"}}
