#!/usr/bin/env python3
"""Evaluate each generated model/modifier collection against ONE frozen real set."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

from knn_precision_recall import knn_squared_radii, paired_subsamples, precision_recall, validate_ks
from laion_face_experiment import (
    DEFAULT_EXPERIMENT, ROOT, atomic_json, csv_bytes, digest_bytes,
    directory_lock, json_bytes, project_path, sha256_file,
)
from precision_recall_data import discover_generated_dirs, load_inputs, validate_destinations
from vgg16_features import VGG16Encoder, cached_features

DEFAULT_GENERATED_ROOT = ROOT / "data/generated/laion_face_keep1k_v1/512"
DEFAULT_OUTPUT = ROOT / "outputs/laion_face_keep1k_v1/512/precision_recall"
DEFAULT_CACHE = ROOT / ".cache/laion_face_precision_recall"


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


def fraction(value):
    number = float(value)
    if not math.isfinite(number) or not 0 < number <= 1:
        raise argparse.ArgumentTypeError("must satisfy 0 < fraction <= 1")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--generated-root", type=Path, default=DEFAULT_GENERATED_ROOT)
    parser.add_argument("--generated-dirs", type=Path, nargs="+", help="Explicit run directories override discovery")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE / "features")
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_CACHE / "weights")
    parser.add_argument("--expected-count", type=positive_int, default=1000)
    parser.add_argument("--k", type=positive_int, nargs="+", default=[3], help="e.g. --k 3 5 10")
    parser.add_argument("--batch-size", type=positive_int, default=16)
    parser.add_argument("--chunk-size", type=positive_int, default=256)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--seed", type=nonnegative_int, default=42, help="Evaluation/subsampling seed, not generation seed")
    parser.add_argument("--missing-policy", choices=("error", "skip"), default="error")
    parser.add_argument("--paired-repeats", type=nonnegative_int, default=100,
                        help="Paired stability repeats; 0 disables this additional calculation")
    parser.add_argument("--paired-fraction", type=fraction, default=0.8)
    parser.add_argument("--offline", action="store_true", help="Never download VGG weights")
    parser.add_argument("--dry-run", action="store_true", help="Validate images/metadata; no weights, caches or output writes")
    return parser.parse_args(argv)


def atomic_csv(path, rows):
    temporary = path.with_suffix(".csv.tmp")
    temporary.write_bytes(csv_bytes(rows))
    temporary.replace(path)


def validate_evaluation(inputs, args):
    validate_ks(args.k, len(inputs["references"]))
    for condition in inputs["conditions"]:
        validate_ks(args.k, len(condition["images"]))
    if args.paired_repeats:
        common = set.intersection(*({row["base_prompt_id"] for row in condition["images"]}
                                    for condition in inputs["conditions"]))
        validate_ks(args.k, math.floor(len(common) * args.paired_fraction))
    if args.missing_policy == "error" and inputs["audit"]["excluded_images"]:
        raise ValueError(f"{len(inputs['audit']['excluded_images'])} missing/invalid generated images; "
                         "see audit.json, or explicitly use --missing-policy skip.")


def evaluate(args, encoder_factory=VGG16Encoder):
    reference_dir = project_path(args.reference_dir)
    generated_dirs = ([project_path(path) for path in args.generated_dirs] if args.generated_dirs
                      else discover_generated_dirs(project_path(args.generated_root)))
    output, cache, weights = map(project_path, (args.output_dir, args.cache_dir, args.weights_dir))
    validate_destinations(reference_dir, generated_dirs, (output, cache, weights))
    inputs = load_inputs(reference_dir, generated_dirs, args.expected_count)
    print(f"Reference: {len(inputs['references'])} images, id={inputs['reference_id']}", flush=True)
    for condition in inputs["conditions"]:
        print(f"{condition['condition']}: {len(condition['images'])}/{condition['n_expected']} generated", flush=True)
    print(f"Excluded: {len(inputs['audit']['excluded_images'])}; "
          f"unlisted: {len(inputs['audit']['unlisted_images'])}; "
          f"content duplicate groups: {len(inputs['audit']['exact_content_duplicates'])}", flush=True)
    if args.dry_run:
        validate_evaluation(inputs, args)
        print("Dry run complete: no model weights, feature extraction, or output writes.", flush=True)
        return inputs

    with directory_lock(output, ".precision_recall.lock"):
        config_path = output / "run_config.json"
        existing_config = json.loads(config_path.read_text()) if config_path.is_file() else None
        input_id = digest_bytes(json_bytes(inputs))
        if existing_config is not None and existing_config.get("input_id") != input_id:
            raise ValueError("Evaluation inputs changed; use a new --output-dir.")
        if existing_config is None and (output / "scores.csv").exists():
            raise ValueError("Existing scores have no k-NN configuration; use a new --output-dir.")
        atomic_json(output / "audit.json", inputs["audit"])
        atomic_csv(output / "reference_manifest.csv", inputs["references"])
        atomic_csv(output / "generated_manifest.csv",
                   [row for condition in inputs["conditions"] for row in condition["images"]])
        atomic_json(output / "conditions.json", [
            {key: value for key, value in condition.items() if key != "images"}
            for condition in inputs["conditions"]])
        validate_evaluation(inputs, args)

        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch

        device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        torch.manual_seed(args.seed)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        encoder = encoder_factory(weights, device=device, offline=args.offline)
        protocol = encoder.protocol()
        config = {
            "schema_version": 1, "metric": "Kynkaanniemi et al. 2019 k-NN precision/recall; VGG-16 variant",
            "input_id": input_id, "reference_id": inputs["reference_id"],
            "reference_dir": inputs["reference_dir"], "selection_sha256": inputs["selection_sha256"],
            "generation_runs": inputs["runs"], "feature_protocol": protocol,
            "k": list(args.k), "distance": "euclidean", "distance_computation": "squared euclidean, float64",
            "boundary": "distance <= radius", "self_neighbor": "exclude own row index only",
            "chunk_size": args.chunk_size, "batch_size": args.batch_size, "random_seed": args.seed,
            "deterministic_algorithms": True, "missing_policy": args.missing_policy,
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "reference_policy": "same full frozen reference for every condition and stability repeat",
            "paired_repeats": args.paired_repeats, "paired_fraction": args.paired_fraction,
            "paired_method": "same generated base_prompt_ids without replacement across all conditions",
            "implementation_sha256": {name: sha256_file(Path(__file__).with_name(name)) for name in (
                Path(__file__).name, "knn_precision_recall.py", "precision_recall_data.py", "vgg16_features.py")},
        }
        if existing_config is not None and existing_config != config:
            raise ValueError("Evaluation settings changed; use a new --output-dir.")
        atomic_json(config_path, config)
        atomic_json(output / "status.json", {"primary_complete": False, "paired_complete": False})
        real = cached_features(inputs["references"], protocol, cache, args.batch_size, encoder.images)
        radii = knn_squared_radii(real, args.k, args.chunk_size)
        rows, matrices, identities = [], {}, {}
        by_condition = {condition["condition"]: condition for condition in inputs["conditions"]}
        for condition in inputs["conditions"]:
            images = condition["images"]
            generated = cached_features(images, protocol, cache, args.batch_size, encoder.images)
            scores = precision_recall(real, generated, args.k, args.chunk_size, radii)
            if args.paired_repeats:
                # Memory maps, not copied feature collections.
                matrices[condition["condition"]] = generated
                identities[condition["condition"]] = [row["base_prompt_id"] for row in images]
            for k, score in scores.items():
                row = {"condition": condition["condition"], "run": condition["run"],
                       "generator": condition["generator"], "model": condition["model"],
                       "modifier": condition["modifier"], "modifier_name": condition["modifier"],
                       "status": "baseline" if condition["is_baseline"] else "modifier",
                       **score, "n_real": len(real), "n_generated": len(images),
                       "reference_id": inputs["reference_id"], "k": k, "distance": "euclidean",
                       "random_seed": args.seed, "vgg16_checkpoint": protocol["checkpoint"],
                       "checkpoint_sha256": protocol["checkpoint_sha256"],
                       "feature_layer": protocol["feature_layer"], "preprocessing": protocol["preprocessing"],
                       "baseline_condition": condition["baseline_condition"],
                       "excluded_images": [{"base_prompt_id": item["base_prompt_id"],
                                            "real_id": item["real_id"], "image_path": item["image_path"],
                                            "reason": item["reason"]} for item in condition["excluded"]]}
                rows.append(row)
                print(f"{row['condition']} k={k}: precision={row['precision']:.6f}, recall={row['recall']:.6f}", flush=True)
        by_score = {(row["condition"], row["k"]): row for row in rows}
        counts = {len(condition["images"]) for condition in inputs["conditions"]}
        for row in rows:
            baseline = by_score[(row["baseline_condition"], row["k"])]
            row["delta_precision"] = row["precision"] - baseline["precision"]
            row["delta_recall"] = row["recall"] - baseline["recall"]
            row["equal_generated_counts_across_conditions"] = len(counts) == 1
            row["same_ids_as_baseline"] = (
                {image["base_prompt_id"] for image in by_condition[row["condition"]]["images"]}
                == {image["base_prompt_id"] for image in by_condition[row["baseline_condition"]]["images"]})
        atomic_csv(output / "scores.csv", rows)
        atomic_json(output / "status.json", {"primary_complete": True, "paired_complete": False})
        if args.paired_repeats:
            print(f"Paired stability: {args.paired_repeats} repeats; full real reference remains fixed.", flush=True)
            paired = paired_subsamples(real, matrices, identities,
                                       {key: condition["baseline_condition"] for key, condition in by_condition.items()},
                                       args.k, args.paired_repeats, args.paired_fraction, args.seed, args.chunk_size)
            for table in ("scores", "summary"):
                for row in paired[table]:
                    condition = by_condition[row["condition"]]
                    row.update({"run": condition["run"], "model": condition["model"],
                                "modifier": condition["modifier"], "reference_id": inputs["reference_id"],
                                "random_seed": args.seed})
                atomic_csv(output / f"paired_{table}.csv", paired[table])
            atomic_json(output / "paired_draws.json", {key: value for key, value in paired.items()
                                                       if key not in ("scores", "summary")})
        atomic_json(output / "status.json", {"primary_complete": True,
                                             "paired_complete": bool(args.paired_repeats)})
    print(f"Saved evaluation: {output}", flush=True)
    return rows


if __name__ == "__main__":
    evaluate(parse_args())
