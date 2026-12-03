#!/usr/bin/env python3
"""Encode matched LAION photo/caption/generated triples and save cosine distances.

This script does not build plots. Run plot_laion_face_clip_distances.py afterwards.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path

from clip_distance_utils import cached_embeddings, paired_cosine_distances, save_embedding_archive
from evaluate_laion_face_fid import validate_groups
from laion_face_experiment import (
    DEFAULT_EXPERIMENT, MODELS, ROOT, atomic_json, csv_bytes, directory_lock,
    digest_bytes, json_bytes, load_experiment, project_path, read_csv, reference_image, sha256_file,
)
from safety_tracking import BLOCKED_STATUSES, safety_snapshot

DEFAULT_OUTPUT = ROOT / "outputs/laion_face_keep1k_v1/512/clip_distances"
CLIP_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--generated-dirs", type=Path, nargs="+",
                        help="Complete model run directories; defaults to all three 512px runs")
    parser.add_argument("--output-dir", type=Path, help="Default: outputs/<reference-dir name>/512/clip_distances")
    parser.add_argument("--cache-dir", type=Path,
                        help="Shared batch embedding cache; default: reference-dir/.cache/clip_distances")
    parser.add_argument("--weights-dir", type=Path, default=Path("models/evaluation_cache/clip"))
    parser.add_argument("--expected-count", type=positive_int, default=1000)
    parser.add_argument("--seed-offset", type=int, default=1000)
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--long-captions", choices=("truncate", "error"), default="truncate")
    parser.add_argument("--offline", action="store_true", help="Never download model weights")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate complete inputs and tokenize captions; no weights or output writes")
    return parser.parse_args(argv)


def tokenize_captions(references, tokenize, policy):
    """Audit the real photographs' base captions, never modifier-expanded prompts."""
    import torch

    tokens, audit = [], []
    unique = {}
    for row in references:
        caption = row["caption"]
        if caption not in unique:
            truncated = False
            try:
                token = tokenize([caption], truncate=False)[0]
            except RuntimeError as error:
                if "too long" not in str(error).lower():
                    raise
                if policy == "error":
                    raise ValueError(f"Caption for base_prompt_id={row['base_prompt_id']} exceeds "
                                     "CLIP's 77-token limit; use --long-captions truncate.") from error
                token = tokenize([caption], truncate=True)[0]
                truncated = True
            unique[caption] = (token, truncated)
        token, truncated = unique[caption]
        tokens.append(token)
        audit.append({"base_prompt_id": int(row["base_prompt_id"]), "sample_id": row["sample_id"],
                      "caption": caption, "caption_truncated": truncated,
                      # CLIP's EOT has the largest vocabulary ID; token 0 may be real text.
                      "encoded_token_count": int(token.argmax()) + 1})
    return torch.stack(tokens), audit


class ClipEncoder:
    """Load weights only on a cache miss, with the existing native CLIP precision policy."""

    def __init__(self, clip, device, weights_dir, offline):
        self.clip, self.device = clip, device
        self.weights_dir, self.offline = weights_dir, offline
        self.model = None

    def load(self):
        if self.model is not None:
            return
        checkpoint = self.weights_dir / "ViT-B-32.pt"
        home_cache = Path.home() / ".cache/clip"
        if not checkpoint.exists() and (home_cache / checkpoint.name).is_file():
            self.weights_dir = home_cache
            checkpoint = self.weights_dir / checkpoint.name
        if self.offline:
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Missing offline CLIP weights: {checkpoint}")
            if sha256_file(checkpoint) != CLIP_SHA256:
                raise ValueError(f"Invalid CLIP checkpoint checksum: {checkpoint}")
        self.model, self.preprocess = self.clip.load(
            "ViT-B/32", device=self.device, jit=False, download_root=str(self.weights_dir))
        self.model.eval()
        print(f"Loaded CLIP ViT-B/32 on {self.device}; parameter dtypes: "
              f"{sorted({str(p.dtype) for p in self.model.parameters()})}", flush=True)

    def images(self, paths):
        import torch
        from PIL import Image

        self.load()
        inputs = []
        for path in paths:
            with Image.open(path) as image:
                inputs.append(self.preprocess(image.convert("RGB")))
        with torch.inference_mode():
            return self.model.encode_image(torch.stack(inputs).to(self.device)).float().cpu().numpy()

    def texts(self, tokens):
        import torch

        self.load()
        with torch.inference_mode():
            return self.model.encode_text(torch.stack(tokens).to(self.device)).float().cpu().numpy()


def atomic_csv(path, rows):
    temporary = path.with_suffix(".csv.tmp")
    temporary.write_bytes(csv_bytes(rows))
    temporary.replace(path)


def evaluate(args):
    reference_dir = project_path(args.reference_dir)
    output = (project_path(args.output_dir) if args.output_dir else
              ROOT / "outputs" / reference_dir.name / "512/clip_distances")
    selection, reference_rows, _ = load_experiment(reference_dir)
    caption_source = selection.get("caption_provenance", {}).get("source", "laion")
    if len(reference_rows) != args.expected_count:
        raise ValueError(f"Expected {args.expected_count} reference pairs, found {len(reference_rows)}.")
    ids = sorted(int(row["base_prompt_id"]) for row in reference_rows)
    references = {int(row["base_prompt_id"]): row for row in reference_rows}
    ordered = [references[base_id] for base_id in ids]
    generated_dirs = [project_path(path).resolve() for path in (args.generated_dirs or [
        ROOT / "data/generated" / reference_dir.name / "512" / model for model in MODELS])]
    if len(set(generated_dirs)) != len(generated_dirs) or len({p.name for p in generated_dirs}) != len(generated_dirs):
        raise ValueError("Generated directories must be distinct and have unique folder names (run labels).")
    runs = []
    for directory in generated_dirs:
        checked_refs, groups = validate_groups(reference_dir, directory, args.seed_offset)
        if set(checked_refs) != set(ids):
            raise ValueError("Generated run uses different reference IDs.")
        rows = read_csv(directory / "metadata.csv")
        safety = safety_snapshot(directory, rows)
        status = {(record["model"], record["modifier_name"], int(record["base_prompt_id"])): record["status"]
                  for record in safety}
        runs.append((directory, groups, rows, safety, status))
        print(f"Validated {directory.name}: {len(groups)} categories × {len(ids)} matched pairs; "
              f"{sum(r['status'] in BLOCKED_STATUSES for r in safety)} blocked/suspected images "
              "(retained, with status recorded).", flush=True)

    import clip
    if not callable(getattr(clip, "load", None)):
        raise RuntimeError("Install OpenAI CLIP, not the unrelated PyPI clip package.")
    tokens, audit = tokenize_captions(ordered, clip.tokenize, args.long_captions)
    print(f"Caption audit: {sum(r['caption_truncated'] for r in audit)}/{len(ids)} truncated "
          f"(policy: {args.long_captions}).", flush=True)
    if args.dry_run:
        print("Dry run complete: no embeddings calculated, no weights loaded, no files written.")
        return

    import torch

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    versions = {}
    for name in ("clip", "torch", "torchvision", "Pillow", "numpy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "unknown"
    protocol = {"schema_version": 1, "model": "OpenAI CLIP ViT-B/32", "checkpoint_sha256": CLIP_SHA256,
                "preprocessing": "OpenAI CLIP default RGB resize/center crop",
                "precision": "OpenAI native; embeddings and L2 normalization float32",
                "device": device, "versions": versions, "batch_size": args.batch_size,
                "implementation_sha256": {name: sha256_file(Path(__file__).with_name(name)) for name in
                    (Path(__file__).name, "clip_distance_utils.py")}}
    real_paths = [reference_image(Path(selection["source_dataset"]), row) for row in ordered]
    fake_hashes = {directory.name: {f"{model}/{category}": [sha256_file(images[i]) for i in ids]
                   for (model, category), images in sorted(groups.items())}
                   for directory, groups, _, _, _ in runs}
    config = {"protocol": protocol, "reference_dir": str(reference_dir.resolve()),
              "selection_sha256": sha256_file(reference_dir / "selection.json"),
              "base_prompt_ids": ids, "long_captions": args.long_captions,
              "caption_source": caption_source,
              "comparison": f"matched base_prompt_id; generated vs real image and unmodified {caption_source} caption",
              "distance": "1 - cosine similarity of L2-normalized embeddings",
              "safety_policy": "retain every pair; annotate blocked/legacy-black statuses; no filtering",
              "runs": [{"generator": directory.name, "directory": str(directory),
                        "metadata_sha256": sha256_file(directory / "metadata.csv"),
                        "run_config_sha256": sha256_file(directory / "run_config.json"),
                        "safety_sha256": digest_bytes(json_bytes(safety))}
                       for directory, _, _, safety, _ in runs],
              "generated_image_hashes": fake_hashes}
    cache_dir = project_path(args.cache_dir) if args.cache_dir else reference_dir / ".cache/clip_distances"
    encoder = ClipEncoder(clip, device, project_path(args.weights_dir), args.offline)
    with directory_lock(output, ".clip_distances.lock"):
        config_path = output / "run_config.json"
        if config_path.exists():
            if json.loads(config_path.read_text()) != config:
                raise ValueError("CLIP inputs/settings changed; use a new --output-dir.")
        else:
            if (output / "per_image_distances.csv").exists() or (output / "embeddings").exists():
                raise ValueError("Existing results have no configuration; use a new --output-dir.")
            atomic_json(config_path, config)
        atomic_csv(output / "caption_audit.csv", audit)

        def embed(items, hashes, kind, encode):
            return cached_embeddings(items, hashes, kind, protocol, cache_dir, args.batch_size, encode)

        real_features = embed(real_paths, [r["sha256"] for r in ordered], "image", encoder.images)
        # Deduplicate base captions, then restore the common base_prompt_id order.
        unique_tokens = {}
        for row, token in zip(ordered, tokens):
            unique_tokens.setdefault(row["caption"], token)
        captions = list(unique_tokens)
        caption_features = embed(list(unique_tokens.values()),
                                 [digest_bytes(json_bytes({"text": text, "policy": args.long_captions}))
                                  for text in captions], "text", encoder.texts)
        caption_index = {text: i for i, text in enumerate(captions)}
        caption_features = caption_features[[caption_index[r["caption"]] for r in ordered]]
        save_embedding_archive(output / "embeddings/real_images.npz", real_features, ordered)
        caption_archive = "blip_captions.npz" if caption_source == "blip" else "original_captions.npz"
        save_embedding_archive(output / "embeddings" / caption_archive, caption_features, ordered,
                               token_ids=tokens.numpy())
        distances = []
        for directory, groups, rows, _, status in runs:
            metadata = {(r["model"], r["modifier_name"], int(r["base_prompt_id"])): r for r in rows}
            for (model, category), images in sorted(groups.items()):
                generated = embed([images[i] for i in ids], fake_hashes[directory.name][f"{model}/{category}"],
                                  "image", encoder.images)
                save_embedding_archive(output / "embeddings/generated" / directory.name / f"{category}.npz",
                                       generated, ordered)
                x, y = paired_cosine_distances(generated, real_features, caption_features)
                for index, base_id in enumerate(ids):
                    row = metadata[(model, category, base_id)]
                    result = {"generator": directory.name, "model": model, "modifier_name": category,
                                      "base_prompt_id": base_id, "sample_id": references[base_id]["sample_id"],
                                      "prompt_id": row["prompt_id"], "seed": row["seed"],
                                      "generated_image_path": str(images[base_id]),
                                      "real_image_path": str(real_paths[index]),
                                      "caption": references[base_id]["caption"],
                                      "caption_source": caption_source,
                                      "caption_truncated": audit[index]["caption_truncated"],
                                      "safety_status": status[(model, category, base_id)],
                                      "distance_generated_real_image": float(x[index]),
                                      "distance_generated_caption": float(y[index])}
                    # Preserve the old column only when it actually describes LAION text.
                    if caption_source == "laion":
                        result["distance_generated_original_caption"] = float(y[index])
                    distances.append(result)
                print(f"Saved embeddings and paired distances: {directory.name}/{category}, n={len(ids)}", flush=True)
        atomic_csv(output / "per_image_distances.csv", distances)
    print(f"Finished: {output}. Build plots separately with plot_laion_face_clip_distances.py.", flush=True)


if __name__ == "__main__":
    evaluate(parse_args())
