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
from safety_tracking import SafetyTracker, legacy_record

LEGACY_ENGINE_HASHES = {
    "SD1.4": "80512a7f1d11b43b1f890873b659fbbe93a5782651130e31472b5d91820e7d5c",
    "SD3.5": "d93645c9bf20eb3fd2244252b0f7f234675e1f7157ab1a4e80523cc1fac80c93",
    "FLUX.2_klein_9B": "c8657e247cc2bc4cf48479b5eb2a53a6124c037b6237f3613bbb352feb4c37f3",
}
# This revision recorded native flags and always used SD1.4's default checker.
SD14_CHECKED_ENGINE_HASH = "df718c288112274cf849ef438365d315113dc411bef338acce556e684ac0ce72"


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
            full = tokenizer(texts, padding=False, truncation=False, return_offsets_mapping=True)
            cut = tokenizer(texts, padding=False, truncation=True, max_length=limit, return_offsets_mapping=True)
            for prompt, text, tokens, offsets, kept_offsets in zip(
                    batch, texts, full["input_ids"], full["offset_mapping"], cut["offset_mapping"]):
                modifier_count = modifier_kept = 0
                modifier_status = "none"
                if prompt["modifier_name"] != "none":
                    location = text.find(prompt["prompt"])
                    if location < 0:
                        raise ValueError("Cannot locate the prompt in the tokenizer's chat template.")
                    boundary = location + len(prompt["base_prompt"]) + 2
                    modifier_end = location + len(prompt["prompt"])
                    modifier_count = sum(end > boundary and start < modifier_end for start, end in offsets)
                    modifier_kept = sum(end > boundary and start < modifier_end for start, end in kept_offsets)
                    modifier_status = "full" if modifier_kept == modifier_count else "missing" if not modifier_kept else "partial"
                records.append({"prompt_id": prompt["prompt_id"], "sample_id": prompt["sample_id"],
                                "modifier_name": prompt["modifier_name"], "tokenizer": subfolder,
                                "token_count": len(tokens), "limit": limit,
                                "truncated": len(tokens) > limit,
                                "modifier_token_count": modifier_count, "modifier_tokens_kept": modifier_kept,
                                "modifier_tokens_dropped": modifier_count - modifier_kept,
                                "modifier_status": modifier_status})
    report = output / "token_lengths.csv"
    temporary = report.with_suffix(".csv.tmp")
    temporary.write_bytes(csv_bytes(records))
    temporary.replace(report)
    truncated = Counter(r["tokenizer"] for r in records if r["truncated"])
    modifier_counts = {}
    for row in records:
        by_category = modifier_counts.setdefault(row["tokenizer"], {})
        statuses = by_category.setdefault(row["modifier_name"], {})
        statuses[row["modifier_status"]] = statuses.get(row["modifier_status"], 0) + 1
    atomic_json(output / "token_summary.json", {
        "schema_version": 2,
        "run_config_sha256": sha256_file(output / "run_config.json"),
        "truncated_by_tokenizer": dict(truncated),
        "modifier_status_counts": modifier_counts,
        "policy": "Record truncation; keep original captions and pipeline defaults unchanged.",
    })
    print(f"Token audit: truncation counts {dict(truncated)}; details: {report}", flush=True)


def check_existing(output, config, engine, prompts):
    path = output / "run_config.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        comparable = dict(saved)
        previous = comparable.pop("previous_generator_script_sha256", None)
        compatible_hashes = {LEGACY_ENGINE_HASHES[config["generator"]]}
        if config["generator"] == "SD1.4":
            compatible_hashes.add(SD14_CHECKED_ENGINE_HASH)
        if previous is not None and previous not in compatible_hashes:
            raise ValueError("Unknown previous generation engine fingerprint.")
        if comparable.get("generator_script_sha256") in compatible_hashes:
            # Known revisions retain their sampling behavior with default options.
            comparable["generator_script_sha256"] = config["generator_script_sha256"]
            if config["generator"] == "SD1.4":
                comparable.setdefault("safety_checker", "enabled")
        if comparable != config:
            raise ValueError("Generation settings changed; use a new --output-dir to avoid mixing runs.")
    elif (output / "metadata.csv").exists() or (
            (output / "images").exists() and any((output / "images").iterdir())):
        raise ValueError("Refusing to adopt existing images/metadata without run_config.json.")
    rows = read_csv(output / "metadata.csv") if (output / "metadata.csv").exists() else []
    validate_generated_rows(rows, prompts, engine.MODEL_ID, config["seed_offset"], engine.FIELDNAMES)
    return rows


def refresh_reports(output, config, engine, prompts, variants, tracker):
    rows = check_existing(output, config, engine, prompts)
    complete = [row for row in rows if engine.image_is_complete(
        output / row["image_path"], (config["width"], config["height"]))]
    summary = tracker.report(complete, len(prompts), variants)
    atomic_json(output / "generation_status.json", {
        "n_expected": len(prompts), "n_complete": len(complete), "complete": len(complete) == len(prompts),
        "n_blocked_or_suspected": summary["n_blocked_or_suspected"],
        "n_groups_excluded_from_fid": summary["n_groups_excluded_from_fid"],
    })
    print(f"Safety: {summary['n_blocked_or_suspected']}/{len(complete)} blocked or suspected; "
          f"{summary['n_pipeline_blocked']} confirmed pipeline flags; "
          f"{summary['n_groups_excluded_from_fid']} caption groups excluded from FID.", flush=True)
    return {int(row["prompt_id"]) for row in complete}


def generate(args):
    experiment = project_path(args.experiment_dir)
    selection, references, prompts = load_experiment(experiment)
    spec = MODELS[args.generator]
    script = ROOT / "generation" / spec["folder"] / "generate_dataset.py"
    engine = load_module("laion_generation_engine", script)
    engine.validate_prompts(prompts)
    splits = json.loads((experiment / "prompts/prompt_splits_v2.json").read_text())
    engine.validate_splits(splits, prompts)
    resolution = str(args.width) if args.width == args.height else f"{args.width}x{args.height}"
    run_name = args.generator + ("_no_safety_checker" if args.disable_safety_checker else "")
    output = project_path(args.output_dir) if args.output_dir else (
        ROOT / "data/generated" / experiment.name / resolution / run_name)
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
    if args.generator == "SD1.4":
        config["safety_checker"] = "disabled" if args.disable_safety_checker else "enabled"
    # A smoke test selects whole baseline/modifier groups; its size is not a run setting.
    variants = len(prompts) // len(references)
    limit = None if args.max_base_prompts is None else min(len(references), args.max_base_prompts) * variants
    requested = len(prompts) if limit is None else limit
    rows = check_existing(output, config, engine, prompts)
    print(f"Generator: {args.generator}; references: {len(references)}; variants: {variants}")
    print(f"Images this invocation: {requested}/{len(prompts)}; metadata rows already saved: {len(rows)}")
    print(f"Resolution: {args.width}x{args.height}; output: {output}")
    if args.generator == "SD1.4":
        print(f"Pipeline safety checker: {config['safety_checker']}")
    if args.dry_run:
        print("Dry run complete; no model/tokenizer downloads or output writes.")
        return
    if args.reports_only and not (output / "run_config.json").exists():
        raise ValueError("--reports-only needs an existing generation run.")
    with directory_lock(output, ".run.lock"), engine.seed_offset_lock(output, args.seed_offset):
        # Recheck after taking both locks, including the existing engine's writer lock.
        check_existing(output, config, engine, prompts)
        if not (output / "run_config.json").exists():
            atomic_json(output / "run_config.json", config)
        else:
            saved_config = json.loads((output / "run_config.json").read_text())
            if saved_config["generator_script_sha256"] != config["generator_script_sha256"]:
                atomic_json(output / "run_config.json", {
                    **config, "previous_generator_script_sha256": saved_config["generator_script_sha256"]})
        token_summary_path = output / "token_summary.json"
        token_summary = json.loads(token_summary_path.read_text()) if token_summary_path.exists() else {}
        if (not (output / "token_lengths.csv").exists() or token_summary.get("schema_version") != 2
                or token_summary.get("run_config_sha256") != sha256_file(output / "run_config.json")):
            token_audit(prompts, args.generator, engine.MODEL_ID, output)
        tracker = SafetyTracker(output, safety_checker_disabled=args.disable_safety_checker)
        if args.reports_only:
            refresh_reports(output, config, engine, prompts, variants, tracker)
            return
        # Adopt pre-tracking metadata once. A new orphan PNG without a flag event
        # is instead regenerated, recovering the flag lost between save and journal.
        for row in rows:
            key = (int(row["prompt_id"]), int(row["seed"]), row["model"])
            if key not in tracker.records and engine.image_is_complete(
                    output / row["image_path"], (args.width, args.height)):
                tracker.append(legacy_record(output, row))
        force_ids = set()
        for prompt in prompts[:requested]:
            pid, seed = int(prompt["prompt_id"]), int(prompt["base_prompt_id"]) + args.seed_offset
            image = output / f"images/p{pid:04d}_s{seed:04d}.png"
            if engine.image_is_complete(image, (args.width, args.height)):
                event = tracker.records.get((pid, seed, engine.MODEL_ID))
                if event is None or event["image_sha256"] != sha256_file(image):
                    force_ids.add(pid)
        engine_args = SimpleNamespace(
            model=engine.MODEL_ID, prompts=experiment / "prompts/prompts_v2.json",
            splits=experiment / "prompts/prompt_splits_v2.json", output_dir=output,
            seed_offset=args.seed_offset, limit_prompts=limit, batch_size=args.batch_size,
            width=args.width, height=args.height, num_inference_steps=config["num_inference_steps"],
            guidance_scale=config["guidance_scale"],
            image_result_callback=tracker.record,
            force_prompt_ids=force_ids,
            disable_safety_checker=args.disable_safety_checker,
        )
        try:
            engine.generate_dataset(engine_args)
        finally:
            # The append-only flag journal is also recoverable after a hard Slurm kill.
            complete_ids = refresh_reports(output, config, engine, prompts, variants, tracker)
        if not {p["prompt_id"] for p in prompts[:requested]}.issubset(complete_ids):
            raise RuntimeError("Generation returned with incomplete requested images.")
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
    parser.add_argument("--disable-safety-checker", action="store_true",
                        help="SD1.4 only: disable the checker; default output gets _no_safety_checker suffix.")
    parser.add_argument("--max-base-prompts", type=int, help="Smoke test: first N complete groups of seven.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--reports-only", action="store_true",
                        help="Refresh token/safety reports for saved images without generating images.")
    args = parser.parse_args(argv)
    if args.disable_safety_checker and args.generator != "SD1.4":
        parser.error("--disable-safety-checker is only supported for SD1.4")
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
