#!/usr/bin/env python3
"""Run FG-IAA solo and pairwise assessment without Jupyter; see --help."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
import fcntl
import os
from pathlib import Path
import sys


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
    parser.add_argument("--mode", choices=["both", "solo", "pairwise"], default="both")
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--pair-batch-size", type=positive_int,
                        help="Pairs per batch; defaults to --batch-size")
    parser.add_argument("--patch-seed", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--pair-output-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path,
                        help="Project evaluation assets (default: models/evaluation_cache)")
    parser.add_argument("--fg-iaa-repo", type=Path)
    parser.add_argument("--fgaesq-checkpoint", type=Path)
    parser.add_argument("--clip-checkpoint", type=Path)
    parser.add_argument("--device", default="cuda", help="cuda, cuda:0 or cpu; no silent CPU fallback")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate images and pairs without loading models")
    parser.add_argument("--rebuild-reports-only", action="store_true", help="Rebuild saved reports without GPU")
    parser.add_argument("--save-solo-plots", action="store_true", help="Save matched solo score and delta plots")
    parser.add_argument("--save-plots", action="store_true",
                        help="Save matched score and delta plots for the selected modes")
    parser.add_argument("--histogram-bins", type=positive_int, default=30)
    args = parser.parse_args(argv)
    if args.dry_run and args.rebuild_reports_only:
        parser.error("--dry-run and --rebuild-reports-only cannot be combined")
    if args.save_solo_plots and args.mode == "pairwise":
        parser.error("--save-solo-plots requires solo or both mode")
    return args


@contextmanager
def output_lock(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / ".run.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another CLI job is using {output_dir}") from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def configure_device(torch, device):
    """Resolve index-free CUDA to the current visible GPU, preserving cache config."""
    requested = torch.device(device)
    if requested.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; run in a GPU allocation or pass --device cpu")
        index = requested.index if requested.index is not None else torch.cuda.current_device()
        torch.cuda.set_device(index)
        print("Device:", device, torch.cuda.get_device_name(index))
    else:
        print("Device:", device)


def run(args):
    from image_scoring_utils import load_metadata, score_dataset, save_reports
    from fg_iaa_pairwise import build_pairs, save_pair_reports, PAIR_SCORE_COLUMNS

    PROJECT_ROOT = args.project_root.expanduser().resolve()

    def rooted(path):
        path = path.expanduser()
        return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()

    OUTPUT_DIR = rooted(args.output_dir or Path("outputs/image_scores/fg_iaa"))
    PAIR_OUTPUT_DIR = rooted(args.pair_output_dir) if args.pair_output_dir else OUTPUT_DIR / "pairwise"
    if OUTPUT_DIR == PAIR_OUTPUT_DIR:
        raise ValueError("Solo and pairwise output directories must differ")
    RUN_SOLO = args.mode in {"both", "solo"}
    RUN_PAIRWISE = args.mode in {"both", "pairwise"}
    PATCH_SEED = args.patch_seed
    CACHE_DIR = rooted(args.cache_dir or Path("models/evaluation_cache"))
    FG_IAA_REPO = rooted(args.fg_iaa_repo) if args.fg_iaa_repo else CACHE_DIR / "FG-IAA"
    CLIP_CACHE = CACHE_DIR / "clip"
    FGAESQ_CHECKPOINT = rooted(args.fgaesq_checkpoint) if args.fgaesq_checkpoint else None
    CLIP_CHECKPOINT = rooted(args.clip_checkpoint) if args.clip_checkpoint else None
    OFFLINE = args.offline
    DEVICE = args.device
    os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))
    os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))
    os.environ.setdefault("MPLBACKEND", "Agg")
    if OFFLINE:
        os.environ["HF_HUB_OFFLINE"] = "1"
    SCORE_COLUMNS = ["fg_iaa_score"]
    if not args.rebuild_reports_only:
        data = load_metadata(PROJECT_ROOT, rooted(args.generated_root or Path("data/generated")),
                             args.generators, args.splits, args.max_base_prompts)
        print(data.groupby(["generator", "modifier_name"]).size().unstack(fill_value=0).to_string())
        if RUN_PAIRWISE:
            pairs = build_pairs(data, PATCH_SEED)
        if args.dry_run:
            print(f"Validated {len(data):,} images" +
                  (f" and {len(pairs):,} modifier/baseline pairs" if RUN_PAIRWISE else "") +
                  "; no model loaded.")
            return

    # Locks coordinate CLI jobs; do not run the notebook concurrently in these folders.
    with ExitStack() as locks:
        for folder in sorted({path for enabled, path in [
                (RUN_SOLO, OUTPUT_DIR), (RUN_PAIRWISE, PAIR_OUTPUT_DIR)] if enabled}):
            locks.enter_context(output_lock(folder))
        if args.rebuild_reports_only:
            import pandas as pd
            # Read every requested input before writing any report.
            if RUN_SOLO:
                scored = pd.read_csv(OUTPUT_DIR / "per_image_scores.csv", keep_default_na=False)
            if RUN_PAIRWISE:
                pair_scored = pd.read_csv(PAIR_OUTPUT_DIR / "per_pair_scores.csv", keep_default_na=False)
        else:
            if sys.version_info < (3, 10):
                raise RuntimeError("FG-IAA requires Python 3.10+; use scripts/kernel_fg_iaa.sh --python")
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            CLIP_CACHE.mkdir(parents=True, exist_ok=True)
            import importlib.metadata

            required_packages = ["torch", "torchvision", "clip", "pillow", "numpy", "scikit-image",
                                 "matplotlib", "pandas", "tqdm", "huggingface-hub"]
            missing = []
            for name in required_packages:
                try:
                    importlib.metadata.version(name)
                except importlib.metadata.PackageNotFoundError:
                    missing.append(name)
            if missing:
                raise ImportError(
                    f"Missing packages in this kernel: {', '.join(missing)}. "
                    "Prepare .venv-fg-iaa-py312 using the installation cell in notebooks/evaluation/evaluate_fg_iaa.ipynb."
                )


            import torch
            import clip
            from PIL import Image, ImageFile
            from image_scoring_utils import package_versions, file_sha256

            if not callable(getattr(clip, "load", None)) or not callable(getattr(clip, "available_models", None)):
                raise ImportError("Expected OpenAI CLIP; use the pinned notebook installation")
            if "ViT-B/16" not in clip.available_models():
                raise RuntimeError("The installed CLIP does not provide ViT-B/16")
            configure_device(torch, DEVICE)

            import importlib
            import subprocess
            import types
            from huggingface_hub import hf_hub_download

            if not FG_IAA_REPO.exists():
                if OFFLINE:
                    raise FileNotFoundError(f"Clone FG-IAA on a node with network access first: {FG_IAA_REPO}")
                FG_IAA_REPO.parent.mkdir(parents=True, exist_ok=True)
                subprocess.check_call([
                    "git", "clone", "--depth", "1", "https://github.com/yzc-ippl/FG-IAA.git", str(FG_IAA_REPO)
                ])
            utils_dir = FG_IAA_REPO / "FGAesQ_Inference/utils"
            source_paths = {name: utils_dir / name for name in ["FGAesQ.py", "DiffToken.py", "data_utils.py"]}
            for path in source_paths.values():
                if not path.is_file():
                    raise FileNotFoundError(f"Incomplete FG-IAA source checkout: {path}")

            # Upstream uses the generic package name 'utils'; bind it to this checkout explicitly.
            if "utils" in sys.modules:
                locations = [Path(p).resolve() for p in getattr(sys.modules["utils"], "__path__", [])]
                if utils_dir.resolve() not in locations:
                    raise ImportError("An unrelated 'utils' module is loaded. Restart this dedicated kernel.")
            else:
                package = types.ModuleType("utils")
                package.__path__ = [str(utils_dir)]
                sys.modules["utils"] = package
            fgaesq_module = importlib.import_module("utils.FGAesQ")
            DiffToken = importlib.import_module("utils.DiffToken").DiffToken
            # Undo the upstream data utility's permissive handling of truncated images.
            ImageFile.LOAD_TRUNCATED_IMAGES = False

            checkpoint_path = (
                Path(FGAESQ_CHECKPOINT).expanduser().resolve() if FGAESQ_CHECKPOINT else
                Path(hf_hub_download(repo_id="yzc002/FGAesQ", filename="FGAesQ.pt", local_files_only=OFFLINE))
            )
            if not checkpoint_path.is_file():
                raise FileNotFoundError(checkpoint_path)

            backbone_path = (Path(CLIP_CHECKPOINT).expanduser().resolve() if CLIP_CHECKPOINT else
                             CLIP_CACHE / "ViT-B-16.pt")
            if CLIP_CHECKPOINT is not None or OFFLINE:
                if not backbone_path.is_file():
                    raise FileNotFoundError(f"Provide the OpenAI CLIP ViT-B/16 checkpoint: {backbone_path}")
                clip_source = str(backbone_path)
            else:
                clip_source = "ViT-B/16"
            backbone, clip_preprocess = clip.load(clip_source, device="cpu", jit=False, download_root=str(CLIP_CACHE))

            # Inject the already loaded backbone into the upstream constructor; keep global clip.load unchanged.
            original_clip_api = fgaesq_module.clip
            def load_prepared_backbone(name, device="cpu"):
                if name != "ViT-B/16" or device != "cpu":
                    raise ValueError("Unexpected upstream CLIP initialization request")
                return backbone, clip_preprocess
            try:
                fgaesq_module.clip = types.SimpleNamespace(load=load_prepared_backbone)
                model = fgaesq_module.FGAesQ(pretrained_path=None)
            finally:
                fgaesq_module.clip = original_clip_api

            state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state_dict, strict=True)
            del state_dict
            model = model.float().to(DEVICE).eval()
            model.requires_grad_(False)
            preprocessor = DiffToken(clip_model=model.clip_model, patch_selection="random")
            print("Loaded FGAesQ and DiffToken")

            import hashlib
            import json
            import random

            # Record the exact source and weights used, including the CLIP positional embeddings.
            RUN_CONFIG = {
                "scorer": "fg_iaa", "model": "FGAesQ", "inference_mode": "single_image",
                "checkpoint_sha256": file_sha256(checkpoint_path),
                "clip_checkpoint_sha256": file_sha256(backbone_path),
                "source_sha256": {name: file_sha256(path) for name, path in source_paths.items()},
                "patch_selection": "random", "patch_seed": PATCH_SEED, "patch_samples_per_image": 1,
                "patch_seed_fields": ["generator", "model", "base_prompt_id", "seed", "split"],
                "patch_size": preprocessor.patch_size, "token_count": preprocessor.hidden_size,
                "initial_hidden_size": preprocessor.initial_hidden_size,
                "importance_threshold": preprocessor.importance_threshold,
                "preprocessing": "official_DiffToken_rgb_native_resolution_is_train_false",
                "precision": "float32", "device": DEVICE, "score_scale": "expected_rating_1_to_10",
                "packages": package_versions(required_packages),
            }

            def sampling_seed(row):
                identity = [PATCH_SEED, row.generator, row.model, int(row.base_prompt_id), int(row.seed), row.split]
                return int.from_bytes(hashlib.sha256(json.dumps(identity).encode()).digest()[:8], "big")

            @torch.inference_mode()
            def score_batch(batch):
                prepared = []
                for row in batch.itertuples(index=False):
                    previous_state = random.getstate()
                    try:
                        random.seed(sampling_seed(row))
                        with Image.open(row.resolved_image_path) as image:
                            tensors = preprocessor.process_image(image.convert("RGB"), is_train=False)
                        prepared.append(tensors)
                    except Exception as error:
                        raise RuntimeError(f"FG-IAA preprocessing failed for {row.resolved_image_path}") from error
                    finally:
                        random.setstate(previous_state)
                patches = torch.stack([item[0] for item in prepared]).to(DEVICE)
                positions = torch.stack([item[1] for item in prepared]).to(DEVICE)
                masks = torch.stack([item[2] for item in prepared]).long().to(DEVICE)
                scores = model(patches, positions, masks).reshape(-1)
                if scores.numel() != len(batch):
                    raise ValueError("FGAesQ must return one scalar score per image")
                return {"fg_iaa_score": scores.float().cpu().tolist()}

            if RUN_PAIRWISE:
                from fg_iaa_pairwise import build_pairs, prepare_similarity_pair, PAIR_SCORE_COLUMNS
                import fg_iaa_pairwise
                from PIL import Image as PairImage

                pair_preprocessor = DiffToken(clip_model=model.clip_model, patch_selection="similarity")
                PAIR_RUN_CONFIG = {
                    **RUN_CONFIG,
                    "inference_mode": "pairwise",
                    "pair_order": ["modified", "baseline"],
                    "patch_selection": "similarity",
                    "patch_seed_fields": ["generator", "model", "base_prompt_id", "seed", "split", "modifier_name"],
                    "patch_seed_algorithm": "sha256_identity_first_32_bits_python_random",
                    "patch_samples_per_pair": 1,
                    "preprocessing": "official_DiffToken_pair_alignment_strict_similarity_is_train_false",
                    "pair_helper_sha256": file_sha256(Path(fg_iaa_pairwise.__file__)),
                    "similarity_failure_policy": "raise_no_fallback",
                    "delta_definition": "modified_score_minus_baseline_score",
                }
                PAIR_RUN_CONFIG.pop("patch_samples_per_image", None)
                print(f"Pairwise: {len(pairs):,} pairs; fixed order (modified, baseline)")

                @torch.inference_mode()
                def score_pair_batch(batch):
                    prepared = []
                    for row in batch.itertuples(index=False):
                        previous_state = random.getstate()
                        try:
                            random.seed(int(row.patch_seed))
                            with PairImage.open(row.modified_resolved_image_path) as modified, \
                                    PairImage.open(row.baseline_resolved_image_path) as baseline:
                                prepared.append(prepare_similarity_pair(
                                    pair_preprocessor, modified.convert("RGB"), baseline.convert("RGB")))
                        except Exception as error:
                            raise RuntimeError(
                                f"FG-IAA pair preprocessing failed: {row.modified_resolved_image_path} "
                                f"versus {row.baseline_resolved_image_path}") from error
                        finally:
                            random.setstate(previous_state)
                    results = {}
                    for column, offset in [("modified_score", 0), ("baseline_score", 3)]:
                        patches = torch.stack([item[offset] for item in prepared]).to(DEVICE)
                        positions = torch.stack([item[offset + 1] for item in prepared]).to(DEVICE)
                        masks = torch.stack([item[offset + 2] for item in prepared]).long().to(DEVICE)
                        scores = model(patches, positions, masks).reshape(-1)
                        if scores.numel() != len(batch):
                            raise ValueError("FGAesQ must return one score per image in each pair")
                        results[column] = scores.float().cpu().tolist()
                    return results

            if RUN_SOLO:
                scored = score_dataset(data, score_batch, SCORE_COLUMNS, OUTPUT_DIR,
                                       RUN_CONFIG, args.batch_size)
            if RUN_PAIRWISE:
                pair_scored = score_dataset(pairs, score_pair_batch, PAIR_SCORE_COLUMNS,
                                           PAIR_OUTPUT_DIR, PAIR_RUN_CONFIG,
                                           args.pair_batch_size or args.batch_size, export_scores=False)

        if RUN_SOLO:
            means, deltas = save_reports(scored, SCORE_COLUMNS, SCORE_COLUMNS, OUTPUT_DIR)
            print(means.to_string(index=False))
            print(deltas.to_string(index=False))
            print("Solo results:", OUTPUT_DIR)
        if RUN_PAIRWISE:
            summary = save_pair_reports(pair_scored, PAIR_OUTPUT_DIR)
            print(summary.to_string(index=False))
            print("Pairwise results:", PAIR_OUTPUT_DIR)
        if args.save_plots or args.save_solo_plots:
            from fg_iaa_plots import save_fg_iaa_plots
            paths = save_fg_iaa_plots(
                OUTPUT_DIR, solo=scored if RUN_SOLO else None,
                pairwise=pair_scored if RUN_PAIRWISE and args.save_plots else None,
                bins=args.histogram_bins, dpi=300)
            print(f"Saved {len(paths)} figures in PNG and PDF")
        print("Finished", flush=True)


if __name__ == "__main__":
    run(parse_args())
