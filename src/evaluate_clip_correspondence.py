#!/usr/bin/env python3
"""CLIP ViT-B/32 correspondence: base text for all images, full text for modifiers."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--generated-root", type=Path, default=Path("data/generated"))
    parser.add_argument("--generators", nargs="+")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/image_scores/clip_correspondence"))
    parser.add_argument("--cache-dir", type=Path, default=Path("models/evaluation_cache/clip"))
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--max-base-prompts", type=positive_int, help="Optional small validation run")
    parser.add_argument("--offline", action="store_true", help="Require already cached weights")
    parser.add_argument("--dry-run", action="store_true", help="Check metadata, images and token lengths only")
    parser.add_argument("--rebuild-reports-only", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args(argv)


def tokenize_texts(data, tokenize):
    """Tokenize each distinct required text, refusing silent truncation."""
    texts = list(dict.fromkeys([
        *data.base_prompt.tolist(),
        *data.loc[data.modifier_name.ne("none"), "prompt"].tolist(),
    ]))
    result = {}
    for text in texts:
        try:
            result[text] = tokenize([text], truncate=False)[0]
        except RuntimeError as error:
            raise ValueError(f"CLIP cannot encode the complete prompt (77-token limit): {text!r}") from error
    return result


class CorrespondenceScorer:
    def __init__(self, model, preprocess, tokens, device, batch_size):
        import torch
        import torch.nn.functional as F

        self.model, self.preprocess, self.device = model, preprocess, device
        self.text_features = {}
        texts = list(tokens)
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                chunk = texts[start:start + batch_size]
                inputs = torch.stack([tokens[text] for text in chunk]).to(device)
                features = F.normalize(model.encode_text(inputs).float(), dim=-1).cpu()
                self.text_features.update(zip(chunk, features))

    def __call__(self, batch):
        import torch
        import torch.nn.functional as F
        from PIL import Image

        inputs = []
        for path in batch.resolved_image_path:
            with Image.open(path) as image:
                inputs.append(self.preprocess(image.convert("RGB")))
        with torch.inference_mode():
            images = F.normalize(self.model.encode_image(torch.stack(inputs).to(self.device)).float(), dim=-1)
            columns = {"clip_sim_base": "base_prompt"}
            if batch.modifier_name.ne("none").all():
                columns["clip_sim_full"] = "prompt"
            values = {}
            for metric, column in columns.items():
                texts = torch.stack([self.text_features[text] for text in batch[column]]).to(self.device)
                values[metric] = (images * texts).sum(dim=-1).cpu().tolist()
        return values


def save_reports(scored, output_dir, plots=True):
    import pandas as pd

    output_dir.mkdir(parents=True, exist_ok=True)
    summary = scored.groupby(["generator", "model", "modifier_name"], as_index=False).agg(
        count=("clip_sim_base", "count"),
        clip_sim_base_mean=("clip_sim_base", "mean"),
        clip_sim_base_std=("clip_sim_base", "std"),
        full_count=("clip_sim_full", "count"),
        clip_sim_full_mean=("clip_sim_full", "mean"),
        clip_sim_full_std=("clip_sim_full", "std"),
    )
    summary.to_csv(output_dir / "summary.csv", index=False)
    if plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        groups = list(scored.groupby(["generator", "model"], sort=True))
        model_titles = {
            "black-forest-labs/FLUX.2-klein-9B": "FLUX.2 klein 9B",
            "CompVis/stable-diffusion-v1-4": "Stable Diffusion 1.4",
            "stabilityai/stable-diffusion-3.5-medium": "Stable Diffusion 3.5 Medium",
        }
        modifiers = sorted(set(scored.modifier_name) - {"none"})
        for metric, labels in [("clip_sim_base", ["none", *modifiers]),
                               ("clip_sim_full", modifiers)]:
            valid = pd.to_numeric(scored[metric], errors="raise").dropna()
            if valid.empty:
                continue
            # Keep a common scale across the separate figures for this metric.
            margin = max(float(valid.max() - valid.min()) * 0.05, 0.01)
            limits = (float(valid.min()) - margin, float(valid.max()) + margin)
            for (generator, model), frame in groups:
                if frame[metric].dropna().empty:
                    continue
                fig, ax = plt.subplots(figsize=(8, 5))
                for position, modifier in enumerate(labels, 1):
                    values = frame.loc[frame.modifier_name.eq(modifier), metric].dropna()
                    if not values.empty:
                        ax.boxplot([values.to_numpy()], positions=[position], widths=0.6)
                display_labels = [label.replace("_", " ").capitalize() for label in labels]
                ax.set_xticks(range(1, len(labels) + 1), display_labels, rotation=30, ha="right")
                ax.set_title(model_titles.get(model, model.rsplit("/", 1)[-1]))
                ax.set_ylabel("Cosine similarity")
                ax.set_ylim(*limits)
                ax.grid(axis="y", alpha=0.25)
                fig.tight_layout()
                model_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", model)
                figure_dir = output_dir / "plots" / generator
                figure_dir.mkdir(parents=True, exist_ok=True)
                stem = figure_dir / f"{model_slug}_{metric}_boxplot"
                fig.savefig(str(stem) + ".png", dpi=300, bbox_inches="tight")
                fig.savefig(str(stem) + ".pdf", bbox_inches="tight")
                plt.close(fig)
    return summary


def run(args):
    import pandas as pd
    from image_scoring_utils import load_metadata, score_dataset, file_sha256, package_versions

    root = args.project_root.expanduser().resolve()

    def rooted(path):
        path = path.expanduser()
        return (root / path).resolve() if not path.is_absolute() else path.resolve()

    output = rooted(args.output_dir)
    if args.rebuild_reports_only:
        scored = pd.read_csv(output / "per_image_scores.csv", keep_default_na=False)
        for column in ["clip_sim_base", "clip_sim_full"]:
            scored[column] = pd.to_numeric(scored[column].replace("", float("nan")), errors="raise")
        print(save_reports(scored, output, not args.no_plots).to_string(index=False))
        return

    data = load_metadata(root, rooted(args.generated_root), args.generators,
                         max_base_prompts=args.max_base_prompts)
    import clip
    if not callable(getattr(clip, "load", None)):
        raise RuntimeError("Install OpenAI CLIP, not the unrelated PyPI clip package")
    tokens = tokenize_texts(data, clip.tokenize)
    print(data.groupby(["generator", "modifier_name"]).size().unstack(fill_value=0).to_string())
    if args.dry_run:
        print(f"Validated {len(data):,} images and {len(tokens):,} unique texts; no weights loaded.")
        return

    import torch
    cache_dir = rooted(args.cache_dir)
    # Reuse either the project's evaluation cache or the original CLIP cache.
    default_cache = Path.home() / ".cache/clip"
    if not (cache_dir / "ViT-B-32.pt").is_file() and (default_cache / "ViT-B-32.pt").is_file():
        cache_dir = default_cache
    checkpoint = cache_dir / "ViT-B-32.pt"
    if args.offline and not checkpoint.is_file():
        raise FileNotFoundError(f"ViT-B/32 weights missing: {checkpoint}; run once without --offline")
    if args.offline:
        expected = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
        if file_sha256(checkpoint) != expected:
            raise ValueError(f"Invalid ViT-B/32 checkpoint checksum: {checkpoint}")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    # Loading by official model name also checks the checkpoint checksum.
    model, preprocess = clip.load("ViT-B/32", device=device, jit=False, download_root=str(cache_dir))
    model.eval()
    parameter_dtypes = sorted({str(parameter.dtype) for parameter in model.parameters()})
    print(f"CLIP device: {device}; parameter dtypes: {parameter_dtypes}; "
          "embedding normalization and cosine: float32", flush=True)
    scorer = CorrespondenceScorer(model, preprocess, tokens, device, args.batch_size)
    config = {
        "scorer": "openai_clip_correspondence", "model": "ViT-B/32",
        "checkpoint_sha256": file_sha256(checkpoint), "device": device,
        "preprocessing": "openai_clip_default_rgb", "text_truncation": False,
        "metric": "cosine_similarity_float32", "batch_size": args.batch_size,
        "precision_policy": "openai_clip_native", "parameter_dtypes": parameter_dtypes,
        "script_sha256": file_sha256(Path(__file__)),
        "packages": package_versions(["clip", "torch", "torchvision", "pillow"]),
    }
    frames = []
    for modified, name in [(False, "base_only"), (True, "with_modifiers")]:
        subset = data.loc[data.modifier_name.ne("none").eq(modified)]
        if subset.empty:
            continue
        columns = ["clip_sim_base"] + (["clip_sim_full"] if modified else [])
        frames.append(score_dataset(subset, scorer, columns, output / name, config,
                                    batch_size=args.batch_size, export_scores=False))
    scored = pd.concat(frames, ignore_index=True)
    if "clip_sim_full" not in scored:
        scored["clip_sim_full"] = float("nan")
    scored = scored.sort_values(["generator", "base_prompt_id", "seed", "modifier_name"])
    columns = ["generator", "model", "image_path", "prompt_id", "base_prompt_id", "seed",
               "split", "modifier_name", "base_prompt", "prompt", "clip_sim_base", "clip_sim_full"]
    scored[columns].to_csv(output / "per_image_scores.csv", index=False)
    (output / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(save_reports(scored, output, not args.no_plots).to_string(index=False))
    print(f"Finished: {output}")


if __name__ == "__main__":
    run(parse_args())
