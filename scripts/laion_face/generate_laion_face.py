"""Generate a frozen LAION-Face experiment with one existing project generator."""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.metadata
import json
import math
from pathlib import Path
import platform
from types import SimpleNamespace

from laion_face_experiment import (
    DEFAULT_EXPERIMENT, MODELS, ROOT, atomic_json, csv_bytes, directory_lock,
    load_experiment, load_module, project_path, read_csv, sha256_file, validate_generated_rows,
)


def package_versions():
    versions = {"python": platform.python_version()}
    for package in ("torch", "diffusers", "transformers", "accelerate", "Pillow", "numpy"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def token_audit(prompts, generator, model, output):
    """Count tokens using the same text formatting and limits as the pipelines."""
    import transformers

    records = []
    for subfolder, limit, class_name in MODELS[generator]["tokenizers"]:
        # Explicit pipeline classes also work with Transformers 5, whose AutoTokenizer
        # requires a model config that Diffusers tokenizer subfolders do not contain.
        tokenizer = getattr(transformers, class_name).from_pretrained(model, subfolder=subfolder)
        for start in range(0, len(prompts), 128):
            batch = prompts[start:start + 128]
            texts = [p["prompt"] for p in batch]
            if generator == "FLUX.2_klein_9B":
                texts = [tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}], tokenize=False,
                    add_generation_prompt=True, enable_thinking=False) for text in texts]
            ids = tokenizer(texts, padding=False, truncation=False)["input_ids"]
            for prompt, tokens in zip(batch, ids):
                records.append({"prompt_id": prompt["prompt_id"], "sample_id": prompt["sample_id"],
                                "modifier_name": prompt["modifier_name"], "tokenizer": subfolder,
                                "token_count": len(tokens), "limit": limit,
                                "truncated": len(tokens) > limit})
    report = output / "token_lengths.csv"
    temporary = report.with_suffix(".csv.tmp")
    temporary.write_bytes(csv_bytes(records))
    temporary.replace(report)
    truncated = Counter(r["tokenizer"] for r in records if r["truncated"])
    atomic_json(output / "token_summary.json", {
        "run_config_sha256": sha256_file(output / "run_config.json"),
        "truncated_by_tokenizer": dict(truncated),
        "policy": "Record truncation; keep original captions and pipeline defaults unchanged.",
    })
    print(f"Token audit: truncation counts {dict(truncated)}; details: {report}", flush=True)


def check_existing(output, config, engine, prompts):
    path = output / "run_config.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != config:
            raise ValueError("Generation settings changed; use a new --output-dir to avoid mixing runs.")
    elif (output / "metadata.csv").exists() or (
            (output / "images").exists() and any((output / "images").iterdir())):
        raise ValueError("Refusing to adopt existing images/metadata without run_config.json.")
    rows = read_csv(output / "metadata.csv") if (output / "metadata.csv").exists() else []
    validate_generated_rows(rows, prompts, engine.MODEL_ID, config["seed_offset"], engine.FIELDNAMES)
    return rows


def generate(args):
    experiment = project_path(args.experiment_dir)
    selection, references, prompts = load_experiment(experiment)
    spec = MODELS[args.generator]
    script = ROOT / "scripts" / spec["folder"] / "generate_dataset.py"
    engine = load_module("laion_generation_engine", script)
    engine.validate_prompts(prompts)
    splits = json.loads((experiment / "prompts/prompt_splits_v2.json").read_text())
    engine.validate_splits(splits, prompts)
    resolution = str(args.width) if args.width == args.height else f"{args.width}x{args.height}"
    output = project_path(args.output_dir) if args.output_dir else (
        ROOT / "data/generated" / experiment.name / resolution / args.generator)
    config = {
        "schema_version": 1, "generator": args.generator, "model": engine.MODEL_ID,
        "experiment_dir": str(experiment.resolve()),
        "selection_sha256": sha256_file(experiment / "selection.json"),
        "prompts_sha256": selection["artifact_sha256"]["prompts/prompts_v2.json"],
        "splits_sha256": selection["artifact_sha256"]["prompts/prompt_splits_v2.json"],
        "generator_script_sha256": sha256_file(script),
        "width": args.width, "height": args.height,
        "seed_offset": args.seed_offset, "batch_size": args.batch_size,
        "num_inference_steps": args.num_inference_steps or spec["steps"],
        "guidance_scale": args.guidance_scale if args.guidance_scale is not None else spec["guidance"],
        "dtype": spec["dtype"], "model_cpu_offload": spec["offload"],
        "n_references": len(references), "n_prompts": len(prompts),
        "package_versions": package_versions(),
    }
    # A smoke test selects whole baseline/modifier groups; its size is not a run setting.
    variants = len(prompts) // len(references)
    limit = None if args.max_base_prompts is None else min(len(references), args.max_base_prompts) * variants
    requested = len(prompts) if limit is None else limit
    rows = check_existing(output, config, engine, prompts)
    print(f"Generator: {args.generator}; references: {len(references)}; variants: {variants}")
    print(f"Images this invocation: {requested}/{len(prompts)}; metadata rows already saved: {len(rows)}")
    print(f"Resolution: {args.width}x{args.height}; output: {output}")
    if args.dry_run:
        print("Dry run complete; no model/tokenizer downloads or output writes.")
        return
    with directory_lock(output, ".run.lock"), engine.seed_offset_lock(output, args.seed_offset):
        # Recheck after taking both locks, including the existing engine's writer lock.
        check_existing(output, config, engine, prompts)
        if not (output / "run_config.json").exists():
            atomic_json(output / "run_config.json", config)
        if not (output / "token_lengths.csv").exists() or not (output / "token_summary.json").exists():
            token_audit(prompts, args.generator, engine.MODEL_ID, output)
        engine_args = SimpleNamespace(
            model=engine.MODEL_ID, prompts=experiment / "prompts/prompts_v2.json",
            splits=experiment / "prompts/prompt_splits_v2.json", output_dir=output,
            seed_offset=args.seed_offset, limit_prompts=limit, batch_size=args.batch_size,
            width=args.width, height=args.height, num_inference_steps=config["num_inference_steps"],
            guidance_scale=config["guidance_scale"],
        )
        engine.generate_dataset(engine_args)
        saved = check_existing(output, config, engine, prompts)
        complete_ids = {int(r["prompt_id"]) for r in saved
                        if engine.image_is_complete(output / r["image_path"], (args.width, args.height))}
        if not {p["prompt_id"] for p in prompts[:requested]}.issubset(complete_ids):
            raise RuntimeError("Generation returned with incomplete requested images.")
        atomic_json(output / "generation_status.json", {
            "n_expected": len(prompts), "n_complete": len(complete_ids),
            "complete": len(complete_ids) == len(prompts),
        })
        print(f"Saved complete images: {len(complete_ids)}/{len(prompts)}", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator", choices=MODELS, required=True)
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed-offset", type=int, default=1000)
    parser.add_argument("--num-inference-steps", type=int)
    parser.add_argument("--guidance-scale", type=float)
    parser.add_argument("--max-base-prompts", type=int, help="Smoke test: first N complete groups of seven.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    for key in ("batch_size", "num_inference_steps", "max_base_prompts"):
        if getattr(args, key) is not None and getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.seed_offset < 0:
        parser.error("--seed-offset must be nonnegative")
    if any(value < 64 or value % 64 for value in (args.width, args.height)):
        parser.error("--width and --height must be positive multiples of 64")
    if args.guidance_scale is not None and (not math.isfinite(args.guidance_scale) or args.guidance_scale < 0):
        parser.error("--guidance-scale must be finite and nonnegative")
    return args


if __name__ == "__main__":
    generate(parse_args())
