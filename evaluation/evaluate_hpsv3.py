#!/usr/bin/env python3
"""Evaluate HPSv3 with full and base prompts without Jupyter; see --help."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--generated-root", type=Path)
    parser.add_argument("--generators", nargs="+")
    parser.add_argument("--splits", nargs="+", choices=["train", "val", "test"])
    parser.add_argument("--max-base-prompts", type=positive_int)
    parser.add_argument("--batch-size", type=positive_int, default=1)
    parser.add_argument("--base-only", action="store_true",
                        help="Score every image with base_prompt only; skip full-prompt inference")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path,
                        help="Project evaluation assets (default: models/evaluation_cache)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model-dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--use-flash-attn", action="store_true")
    parser.add_argument("--qwen-model", default="Qwen/Qwen2-VL-7B-Instruct")
    parser.add_argument("--hps-checkpoint", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate metadata without loading models")
    parser.add_argument("--rebuild-reports-only", action="store_true", help="Rebuild saved scores without GPU")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--histogram-bins", type=positive_int, default=30)
    args = parser.parse_args(argv)
    if args.dry_run and args.rebuild_reports_only:
        parser.error("--dry-run and --rebuild-reports-only cannot be combined")
    return args


@contextmanager
def output_lock(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / ".run.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another CLI job is using {output_dir}") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def score_base_only(data, reward_mu, output_dir, config, batch_size):
    from image_scoring_utils import score_dataset

    def scorer(batch):
        return {"hps_base_prompt": reward_mu(batch, "base_prompt")}

    return score_dataset(data, scorer, ["hps_base_prompt"], output_dir,
                         {**config, "text_protocols": ["base_prompt"]},
                         batch_size, export_scores=False)


def run(args):
    from image_scoring_utils import (
        load_metadata, score_dataset, save_reports, save_distribution_plots,
        save_delta_distribution_plots, save_paired_scatter_plots,
    )

    PROJECT_ROOT = args.project_root.expanduser().resolve()

    def rooted(path):
        path = path.expanduser()
        return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()

    OUTPUT_DIR = rooted(args.output_dir or Path("outputs/image_scores/hps_v3"))
    CACHE_DIR = rooted(args.cache_dir or Path("models/evaluation_cache"))
    os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))
    os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))
    os.environ.setdefault("MPLBACKEND", "Agg")
    DEVICE = args.device
    MODEL_DTYPE = args.model_dtype
    USE_FLASH_ATTN = args.use_flash_attn
    QWEN_MODEL = args.qwen_model
    HPS_CHECKPOINT = rooted(args.hps_checkpoint) if args.hps_checkpoint else None
    OFFLINE = args.offline
    if OFFLINE:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    SCORE_COLUMNS = ["hps_base_prompt"] if args.base_only else ["hps_full_prompt", "hps_base_prompt"]
    print("Results:", OUTPUT_DIR, flush=True)
    if not args.rebuild_reports_only:
        data = load_metadata(PROJECT_ROOT, rooted(args.generated_root or Path("data/generated")),
                             args.generators, args.splits, args.max_base_prompts)
        print(data.groupby(["generator", "modifier_name"]).size().unstack(fill_value=0).to_string())
        if args.dry_run:
            print(f"Validated {len(data):,} images; no model loaded.")
            return

    with output_lock(OUTPUT_DIR):
        if args.rebuild_reports_only:
            import pandas as pd
            scored = pd.read_csv(OUTPUT_DIR / "per_image_scores.csv", keep_default_na=False)
            missing = set(SCORE_COLUMNS) - set(scored.columns)
            if missing:
                requirement = "base prompt mode" if args.base_only else "both prompt modes"
                raise ValueError(f"HPSv3 requires {requirement}; missing columns: {sorted(missing)}")
        else:
            import importlib.metadata

            required_packages = [
                "hpsv3", "torch", "torchvision", "transformers", "peft", "trl", "accelerate",
                "deepspeed", "huggingface-hub", "safetensors", "omegaconf", "fire",
                "pandas", "pillow", "tqdm", "pyyaml", "matplotlib", "tensorboard", "rich",
            ]
            missing = []
            for name in required_packages:
                try:
                    importlib.metadata.version(name)
                except importlib.metadata.PackageNotFoundError:
                    missing.append(name)
            if missing:
                raise ImportError(
                    f"Missing packages in the HPSv3 environment: {', '.join(missing)}. "
                    "Prepare .venv-hpsv3-py312 using the installation cell in notebooks/evaluation/evaluate_hpsv3.ipynb."
                )
            if importlib.metadata.version("transformers") != "4.45.2":
                raise RuntimeError("HPSv3 requires transformers==4.45.2. Use scripts/kernel_hpsv3.sh --python.")

            import torch
            from image_scoring_utils import load_metadata, score_dataset, save_reports, package_versions, file_sha256

            if not torch.cuda.is_available() or torch.device(DEVICE).type != "cuda":
                raise RuntimeError("HPSv3 requires a CUDA GPU. Run inside a Slurm GPU allocation.")
            if MODEL_DTYPE not in {"bfloat16", "float16"}:
                raise ValueError("MODEL_DTYPE must be bfloat16 or float16")
            torch.cuda.set_device(DEVICE)
            if MODEL_DTYPE == "bfloat16" and not torch.cuda.is_bf16_supported():
                raise RuntimeError('This GPU lacks bfloat16 support. Pass --model-dtype float16.')
            print("Device:", DEVICE, torch.cuda.get_device_name(DEVICE))
            print("Model dtype:", MODEL_DTYPE)
            import hashlib
            import inspect
            from importlib.resources import files
            import yaml
            from huggingface_hub import hf_hub_download
            from hpsv3 import HPSv3RewardInferencer

            # Derive an inference config from the installed package's official 7B config.
            config_resource = files("hpsv3").joinpath("config", "HPSv3_7B.yaml")
            inference_config = yaml.safe_load(config_resource.read_text(encoding="utf-8"))
            inference_config.update({
                "model_name_or_path": str(QWEN_MODEL),
                "disable_flash_attn2": not USE_FLASH_ATTN,
                "torch_dtype": MODEL_DTYPE,
                "bf16": MODEL_DTYPE == "bfloat16",
                "fp16": MODEL_DTYPE == "float16",
                "report_to": "none",
            })
            inference_config.pop("deepspeed", None)
            # Keep the official reward token, head, instruction, and image processing settings.
            if not inference_config.get("use_special_tokens") or inference_config.get("output_dim") != 2:
                raise ValueError("Expected the official HPSv3 7B config with reward tokens and two outputs")
            config_text = yaml.safe_dump(inference_config, sort_keys=True)
            config_digest = hashlib.sha256(config_text.encode()).hexdigest()
            config_dir = CACHE_DIR / "hpsv3"
            config_dir.mkdir(parents=True, exist_ok=True)
            config_path = config_dir / f"inference_{config_digest[:16]}.yaml"
            config_path.write_text(config_text, encoding="utf-8")

            checkpoint_path = (
                Path(HPS_CHECKPOINT).expanduser().resolve() if HPS_CHECKPOINT else
                Path(hf_hub_download(
                    repo_id="MizzenAI/HPSv3", filename="HPSv3.safetensors", local_files_only=OFFLINE))
            )
            if not checkpoint_path.is_file():
                raise FileNotFoundError(checkpoint_path)
            if checkpoint_path.suffix != ".safetensors":
                raise ValueError("Use the official HPSv3.safetensors checkpoint")

            inferencer = HPSv3RewardInferencer(
                config_path=str(config_path), checkpoint_path=str(checkpoint_path),
                device=DEVICE, differentiable=False,
            )
            RUN_CONFIG = {
                "scorer": "hpsv3", "version": "v3", "score_component": "mu",
                "checkpoint_sha256": file_sha256(checkpoint_path),
                "inference_config_sha256": config_digest,
                "inference_config": inference_config,
                "inference_source_sha256": file_sha256(inspect.getfile(HPSv3RewardInferencer)),
                "text_protocols": ["prompt"],
                "preprocessing": "official_hpsv3_reward_api",
                "device": DEVICE, "precision": MODEL_DTYPE, "score_scale": "raw_mu",
                "attention": inferencer.model.config._attn_implementation,
                "backbone_commit": getattr(inferencer.model.config, "_commit_hash", None),
                "packages": package_versions(required_packages),
            }

            @torch.inference_mode()
            def reward_mu(batch, prompt_column):
                rewards = inferencer.reward(
                    prompts=batch[prompt_column].tolist(), image_paths=batch.resolved_image_path.tolist())
                if rewards.ndim != 2 or tuple(rewards.shape) != (len(batch), 2):
                    raise ValueError(f"Expected HPSv3 rewards of shape (batch_size, 2), got {rewards.shape}")
                return rewards[:, 0].detach().float().cpu().tolist()


            def score_batch(batch):
                return {"hps_full_prompt": reward_mu(batch, "prompt")}


            def score_base_batch(batch):
                # Identical text for baseline images: reuse their already computed full score.
                values = batch.hps_full_prompt.astype(float).copy()
                needs_inference = batch.prompt.ne(batch.base_prompt)
                if needs_inference.any():
                    values.loc[needs_inference] = reward_mu(batch.loc[needs_inference], "base_prompt")
                return {"hps_base_prompt": values.tolist()}

            if args.base_only:
                scored = score_base_only(data, reward_mu, OUTPUT_DIR, RUN_CONFIG, args.batch_size)
            else:
                scored = score_dataset(
                    data, score_batch, ["hps_full_prompt"], OUTPUT_DIR, RUN_CONFIG,
                    args.batch_size, export_scores=False)
                base_config = {**RUN_CONFIG, "text_protocols": ["base_prompt"]}
                scored = score_dataset(
                    scored, score_base_batch, ["hps_base_prompt"], OUTPUT_DIR / "base_prompt_cache",
                    base_config, args.batch_size, export_scores=False)
        means, deltas = save_reports(scored, SCORE_COLUMNS, SCORE_COLUMNS, OUTPUT_DIR)
        print(means.to_string(index=False))
        print(deltas.to_string(index=False))
        if not args.no_plots:
            paths = save_distribution_plots(
                scored, SCORE_COLUMNS, OUTPUT_DIR, bins=args.histogram_bins,
                dpi=300, standalone=True)
            print(f"Saved {len(paths)} distribution plots under {OUTPUT_DIR / 'plots'}")
            delta_paths = save_delta_distribution_plots(
                scored, SCORE_COLUMNS, OUTPUT_DIR, bins=args.histogram_bins, dpi=300)
            print(f"Saved {len(delta_paths)} paired delta plots in prompt-mode subfolders")
            scatter_paths = save_paired_scatter_plots(scored, SCORE_COLUMNS, OUTPUT_DIR, dpi=300)
            print(f"Saved {len(scatter_paths)} paired scatter plots in prompt-mode subfolders")
        print("Finished:", OUTPUT_DIR, flush=True)


if __name__ == "__main__":
    run(parse_args())
