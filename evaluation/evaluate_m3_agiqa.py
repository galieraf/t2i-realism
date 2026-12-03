#!/usr/bin/env python3
"""Run M3-AGIQA scoring without Jupyter; see --help for job options."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from m3_agiqa_utils import ASPECTS, HF_REVISIONS, SOURCE_REVISION, metric_columns


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aspects", "--aspect", nargs="+", choices=ASPECTS, default=list(ASPECTS))
    parser.add_argument("--prompt-modes", nargs="+", choices=("full_prompt", "base_prompt"),
                        default=["full_prompt"])
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--generated-root", type=Path)
    parser.add_argument("--generators", nargs="+")
    parser.add_argument("--max-base-prompts", type=positive_int)
    parser.add_argument("--output-dir", type=Path,
                        help="Default: m3_agiqa_jobs/full_prompts/<aspects> for full_prompt; "
                             "m3_agiqa_jobs/<prompt modes>/<aspects> for other modes")
    parser.add_argument("--cache-dir", type=Path,
                        help="Project evaluation assets (default: models/evaluation_cache)")
    parser.add_argument("--m3-repo", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate metadata without CUDA or models")
    parser.add_argument("--rebuild-reports-only", action="store_true",
                        help="Read existing per_image_scores.csv without CUDA or models")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--histogram-bins", type=positive_int, default=30)
    args = parser.parse_args(argv)
    try:
        metric_columns(args.aspects, args.prompt_modes)
    except ValueError as exc:
        parser.error(str(exc))
    if args.dry_run and args.rebuild_reports_only:
        parser.error("--dry-run and --rebuild-reports-only cannot be combined")
    return args


@contextmanager
def file_lock(path, *, wait=False):
    """Serialize source setup and reject concurrent writes to the same output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError as exc:
            raise RuntimeError(f"Another job is using {path.parent}; use a separate output directory") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def validate_environment():
    import torch
    from image_scoring_utils import package_versions
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("Use scripts/m3_agiqa_kernel.sh --python or the Slurm launcher")
    if torch.__version__.split("+")[0] != "2.2.0" or torch.version.cuda != "12.1":
        raise RuntimeError("M3-AGIQA expects torch 2.2.0+cu121 in its dedicated environment")
    if not torch.cuda.is_available():
        raise RuntimeError("Run inside a Slurm GPU allocation")
    if not shutil.which("nvcc") or not os.environ.get("CUDA_HOME"):
        raise RuntimeError("Load CUDA/12.1.1 before starting Python; xLSTM needs nvcc")
    torch.cuda.set_device(0)
    print("Python:", sys.executable)
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM (GiB):", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))
    print(subprocess.check_output(["nvcc", "--version"], text=True))
    
    PACKAGE_NAMES = ["torch", "torchvision", "transformers", "peft", "accelerate",
                     "xlstm", "numpy", "pandas", "pillow", "huggingface-hub",
                     "tokenizers", "einops", "dacite", "omegaconf"]
    VERSIONS = package_versions(PACKAGE_NAMES)
    print(VERSIONS)
    return VERSIONS


def prepare_source(M3_REPO, OFFLINE):
    with file_lock(M3_REPO.parent / (M3_REPO.name + ".setup.lock"), wait=True):
        if not M3_REPO.exists():
            if OFFLINE:
                raise FileNotFoundError(f"Prepare the pinned M3-AGIQA checkout first: {M3_REPO}")
            M3_REPO.parent.mkdir(parents=True, exist_ok=True)
            subprocess.check_call(["git", "clone", "--no-checkout",
                                   "https://github.com/strawhatboy/M3-AGIQA.git", str(M3_REPO)])
            subprocess.check_call(["git", "-C", str(M3_REPO), "checkout", "--detach", SOURCE_REVISION])
        actual_revision = subprocess.check_output(
            ["git", "-C", str(M3_REPO), "rev-parse", "HEAD"], text=True).strip()
        if actual_revision != SOURCE_REVISION:
            raise RuntimeError(f"Expected source revision {SOURCE_REVISION}, found {actual_revision}")
        if subprocess.call(["git", "-C", str(M3_REPO), "diff", "--quiet", "HEAD", "--"]) != 0:
            raise RuntimeError("The upstream checkout has tracked changes; use a clean pinned checkout")


def run(args):
    from image_scoring_utils import (
        file_sha256, load_metadata, save_reports, save_distribution_plots,
        save_delta_distribution_plots, save_paired_scatter_plots,
    )

    PROJECT_ROOT = args.project_root.expanduser().resolve()
    def rooted(path):
        path = path.expanduser()
        return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()

    ASPECTS = args.aspects
    PROMPT_MODES = args.prompt_modes
    SCORE_COLUMNS = metric_columns(ASPECTS, PROMPT_MODES)
    default_output = Path("outputs/image_scores/m3_agiqa_jobs")
    if PROMPT_MODES == ["full_prompt"]:
        default_output /= "full_prompts"
    else:
        default_output /= "_".join(PROMPT_MODES)
    default_output /= "_".join(ASPECTS)
    OUTPUT_DIR = rooted(args.output_dir or default_output)
    CACHE_DIR = rooted(args.cache_dir or Path("models/evaluation_cache"))
    M3_REPO = rooted(args.m3_repo or CACHE_DIR / "M3-AGIQA")
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(CACHE_DIR / "torch_extensions/m3_agiqa"))
    os.environ.setdefault("MAX_JOBS", "4")
    os.environ.setdefault("MPLBACKEND", "Agg")
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    print("Metrics:", SCORE_COLUMNS, flush=True)
    print("Results:", OUTPUT_DIR, flush=True)

    if not args.rebuild_reports_only:
        data = load_metadata(PROJECT_ROOT, rooted(args.generated_root or Path("data/generated")),
                             args.generators, splits=None, max_base_prompts=args.max_base_prompts)
        print(data.groupby(["generator", "modifier_name"]).size().unstack(fill_value=0).to_string())
        if args.dry_run:
            print(f"Validated {len(data):,} images; no models loaded.")
            return

    with file_lock(OUTPUT_DIR / ".run.lock"):
        if args.rebuild_reports_only:
            import pandas as pd
            scored = pd.read_csv(OUTPUT_DIR / "per_image_scores.csv", keep_default_na=False)
        else:
            from m3_agiqa_utils import score_aspects
            VERSIONS = validate_environment()
            prepare_source(M3_REPO, args.offline)
            source_files = [p for p in M3_REPO.rglob("*") if p.suffix in {".py", ".yaml"}]
            RUN_CONFIG = {
                "scorer": "m3_agiqa", "source_revision": SOURCE_REVISION,
                "source_sha256": {str(p.relative_to(M3_REPO)): file_sha256(p)
                                  for p in sorted(source_files)},
                "adapter_sha256": file_sha256(PROJECT_ROOT / "evaluation/m3_agiqa_utils.py"),
                "hf_revisions": HF_REVISIONS,
                "aspects": list(ASPECTS), "prompt_modes": list(PROMPT_MODES),
                "score_columns": SCORE_COLUMNS, "score_postprocessing": "official_clip_0_to_5",
                "precision": "cuda_fp16_autocast", "sampling": False, "scoring_seed": 42,
                "batch_size": 1, "packages": VERSIONS,
            }
            config_path = OUTPUT_DIR / "run_config.json"
            if config_path.exists() and json.loads(config_path.read_text()) != RUN_CONFIG:
                raise ValueError("Scoring configuration changed: choose a new --output-dir")
            config_path.write_text(json.dumps(RUN_CONFIG, indent=2, sort_keys=True) + "\n")
            scored = score_aspects(data, ASPECTS, PROMPT_MODES, M3_REPO, OUTPUT_DIR,
                                  RUN_CONFIG, offline=args.offline)
        mean_scores, mean_deltas = save_reports(scored, SCORE_COLUMNS, SCORE_COLUMNS, OUTPUT_DIR)
        print(mean_scores.to_string(index=False))
        print(mean_deltas.to_string(index=False))
        if not args.no_plots:
            paths = save_distribution_plots(scored, SCORE_COLUMNS, OUTPUT_DIR,
                                            bins=args.histogram_bins, dpi=300, standalone=True)
            print(f"Saved {len(paths)} distribution plots under {OUTPUT_DIR / 'plots'}")
            delta_paths = save_delta_distribution_plots(
                scored, SCORE_COLUMNS, OUTPUT_DIR, bins=args.histogram_bins, dpi=300)
            print(f"Saved {len(delta_paths)} paired delta plots in prompt-mode subfolders")
            scatter_paths = save_paired_scatter_plots(scored, SCORE_COLUMNS, OUTPUT_DIR, dpi=300)
            print(f"Saved {len(scatter_paths)} paired scatter plots in prompt-mode subfolders")
        print("Finished:", OUTPUT_DIR, flush=True)


if __name__ == "__main__":
    run(parse_args())
