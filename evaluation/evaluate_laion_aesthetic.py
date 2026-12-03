#!/usr/bin/env python3
"""Batch CLI for the LAION Aesthetic V1 protocol in evaluate_laion_aesthetic.ipynb."""
from __future__ import annotations

import argparse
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
    parser.add_argument("--generators", nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("models/evaluation_cache"))
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-base-prompts", type=positive_int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args(argv)


class AestheticScorer:
    def __init__(self, model, preprocess, head, device):
        self.model, self.preprocess, self.head, self.device = model, preprocess, head, device

    def __call__(self, batch):
        import torch
        import torch.nn.functional as F
        from PIL import Image

        tensors = []
        for path in batch.resolved_image_path:
            with Image.open(path) as image:
                tensors.append(self.preprocess(image.convert("RGB")))
        with torch.inference_mode():
            images = torch.stack(tensors).to(self.device)
            embeddings = F.normalize(self.model.encode_image(images).float(), dim=-1)
            return {"aesthetic_score": self.head(embeddings).flatten().cpu().tolist()}


def run(args):
    from image_scoring_utils import (
        load_metadata, score_dataset, save_reports, file_sha256, package_versions,
        save_distribution_plots, save_delta_distribution_plots, save_paired_scatter_plots,
    )
    root = args.project_root.expanduser().resolve()

    def rooted(path):
        return (root / path.expanduser()).resolve()

    cache, output = rooted(args.cache_dir), rooted(args.output_dir)
    clip_weights = cache / "clip/ViT-L-14.pt"
    head_weights = cache / "sa_0_4_vit_l_14_linear.pth"
    for path in (clip_weights, head_weights):
        if not path.is_file():
            raise FileNotFoundError(f"Required cached weights missing: {path}")
    # Verify the local CLIP checkpoint without allowing downloads on compute nodes.
    import clip
    from clip.clip import _MODELS
    clip_hash = file_sha256(clip_weights)
    if clip_hash != _MODELS["ViT-L/14"].split("/")[-2]:
        raise ValueError(f"Invalid CLIP checkpoint checksum: {clip_weights}")

    data = load_metadata(root, rooted(args.generated_root), args.generators,
                         max_base_prompts=args.max_base_prompts)
    print(data.groupby(["generator", "modifier_name"]).size().unstack(fill_value=0).to_string())
    import torch
    head = torch.nn.Linear(768, 1)
    head.load_state_dict(torch.load(head_weights, map_location="cpu", weights_only=True))
    if args.dry_run:
        print(f"Validated {len(data):,} images, CLIP checksum and aesthetic head; no inference.")
        return

    model, preprocess = clip.load(str(clip_weights), device=args.device, jit=False)
    model.eval()
    head = head.to(args.device).eval()
    config = {
        "scorer": "laion_aesthetic_v1", "clip_model": "ViT-L/14",
        "clip_sha256": clip_hash, "head_sha256": file_sha256(head_weights),
        "preprocessing": "openai_clip_default_rgb", "embedding": "l2_normalized_float32",
        "device": args.device, "batch_size": args.batch_size,
        "script_sha256": file_sha256(Path(__file__)),
        "packages": package_versions(["torch", "torchvision", "clip", "pillow"]),
    }
    scorer = AestheticScorer(model, preprocess, head, args.device)
    metrics = ["aesthetic_score"]
    scored = score_dataset(data, scorer, metrics, output, config, args.batch_size)
    means, deltas = save_reports(scored, metrics, metrics, output)
    print(means.to_string(index=False))
    print(deltas.to_string(index=False))
    if not args.no_plots:
        save_distribution_plots(scored, metrics, output, bins=30, dpi=300, standalone=True)
        save_delta_distribution_plots(scored, metrics, output, bins=30, dpi=300)
        save_paired_scatter_plots(scored, metrics, output, dpi=300)
    print(f"Finished: {output}")


if __name__ == "__main__":
    run(parse_args())
