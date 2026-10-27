#!/usr/bin/env python3
"""Caption the frozen real photographs with BLIP, with atomic batch resume."""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.metadata
import json
import math
from pathlib import Path
import re
import time

from blip_caption_data import DEFAULT_MODEL, DEFAULT_NAME, identity_hash, jsonl_bytes, load_captions
from laion_face_experiment import (
    DEFAULT_EXPERIMENT, ROOT, atomic_json, csv_bytes, directory_lock, load_experiment,
    project_path, reference_image, sha256_file,
)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/captions" / DEFAULT_NAME)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default="main", help="Resolved to a fixed commit on the first run")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--num-beams", type=positive_int, default=3)
    parser.add_argument("--max-new-tokens", type=positive_int, default=50)
    parser.add_argument("--length-penalty", type=float, default=1.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.2,
                        help="Penalty for reused tokens; 1.0 disables it (default: 1.2)")
    parser.add_argument("--no-repeat-ngram-size", type=int, default=3,
                        help="Forbid repeated token n-grams; 0 disables it (default: 3)")
    parser.add_argument("--max-images", type=positive_int, help="Pilot: first N real IDs; resume without this limit")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate source only; no weights, downloads or writes")
    args = parser.parse_args(argv)
    if not math.isfinite(args.length_penalty) or args.length_penalty <= 0:
        parser.error("--length-penalty must be finite and positive")
    if not math.isfinite(args.repetition_penalty) or args.repetition_penalty <= 0:
        parser.error("--repetition-penalty must be finite and positive")
    if args.no_repeat_ngram_size < 0:
        parser.error("--no-repeat-ngram-size must be nonnegative")
    return args


def resolve_snapshot(model, revision, offline):
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(model, revision=revision, local_files_only=offline,
                                 allow_patterns=["*.json", "*.txt", "*.bin", "*.safetensors"]))
    if not re.fullmatch(r"[0-9a-f]{40}", path.name):
        raise ValueError(f"Expected an immutable Hugging Face snapshot, got {path}")
    files = {str(p.relative_to(path)): sha256_file(p) for p in sorted(path.rglob("*"))
             if p.is_file() and p.suffix in {".json", ".txt", ".bin", ".safetensors"}}
    return {"resolved_revision": path.name, "path": path, "artifact_sha256": files}


class BlipCaptioner:
    def __init__(self, snapshot, device, dtype, decoding):
        import torch
        from transformers import BlipForConditionalGeneration, BlipProcessor

        if not any(snapshot.rglob("*.safetensors")):
            version = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
            if version < (2, 6):
                raise RuntimeError("BLIP .bin weights need torch >= 2.6. Use the separate .venv-blip "
                                   "from requirements-blip.txt; keep the generator environment unchanged.")
        self.processor = BlipProcessor.from_pretrained(snapshot, local_files_only=True)
        self.model = BlipForConditionalGeneration.from_pretrained(
            snapshot, local_files_only=True, dtype=getattr(torch, dtype)).to(device).eval()
        self.device, self.dtype, self.decoding = device, getattr(torch, dtype), decoding

    def images(self, paths):
        import torch
        from PIL import Image

        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        with torch.inference_mode():
            tokens = self.model.generate(**inputs, **self.decoding)
        texts = self.processor.batch_decode(tokens, skip_special_tokens=True)
        end = self.model.config.text_config.sep_token_id
        pad = self.model.config.text_config.pad_token_id
        result = []
        for text, sequence in zip(texts, tokens.cpu().tolist()):
            generated = sequence[1:]  # BLIP supplies a single decoder-start token, no text prefix.
            stop = generated.index(end) + 1 if end in generated else len(generated)
            used = generated[:stop]
            result.append({"blip_caption": text, "generated_token_count": sum(t != pad for t in used),
                           "hit_token_limit": end not in generated and len(generated) >= self.decoding["max_new_tokens"]})
        return result


def atomic_bytes(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def caption(args, encoder_factory=BlipCaptioner, snapshot_resolver=resolve_snapshot):
    reference, output = project_path(args.reference_dir), project_path(args.output_dir)
    selection, rows, _ = load_experiment(reference)
    if selection.get("caption_provenance"):
        raise ValueError("Caption the original frozen LAION experiment, not an already recaptioned one.")
    protected = [reference.resolve(), Path(selection["source_dataset"]).resolve()]
    if any(output.resolve() == p or output.resolve().is_relative_to(p) for p in protected):
        raise ValueError("Caption output overlaps the reference dataset.")
    requested = rows[:args.max_images] if args.max_images else rows
    print(f"Validated {len(rows)} real photographs; requested first {len(requested)}. Output: {output}", flush=True)
    if args.dry_run:
        return
    import torch

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cpu" and args.dtype != "float32":
        raise ValueError("Use --dtype float32 for CPU captioning.")
    decoding = {"do_sample": False, "num_beams": args.num_beams, "max_new_tokens": args.max_new_tokens,
                "num_return_sequences": 1, "length_penalty": args.length_penalty,
                "repetition_penalty": args.repetition_penalty,
                "no_repeat_ngram_size": args.no_repeat_ngram_size}
    settings = {
        "schema_version": 1, "caption_source": "blip", "model": args.model,
        "requested_revision": args.revision, "reference_selection_sha256": sha256_file(reference / "selection.json"),
        "reference_identity_sha256": identity_hash(rows), "n_expected": len(rows), "text_prefix": "",
        "device": device, "dtype": args.dtype, "batch_size": args.batch_size, "decoding": decoding,
        "preprocessing": "stored full RGB image; native BlipProcessor; no face crop or EXIF retransposition",
        "versions": {name: importlib.metadata.version(name) for name in
                     ("torch", "transformers", "huggingface_hub", "Pillow", "safetensors")},
        "implementation_sha256": {name: sha256_file(Path(__file__).with_name(name)) for name in
                                  (Path(__file__).name, "blip_caption_data.py")},
    }
    with directory_lock(output, ".caption.lock"):
        config_path = output / "run_config.json"
        existing = json.loads(config_path.read_text()) if config_path.exists() else None
        if existing is not None and {k: existing.get(k) for k in settings} != settings:
            raise ValueError("Caption inputs/settings changed; use a new --output-dir.")
        if existing is None and any(p.name != ".caption.lock" for p in output.iterdir()):
            raise ValueError("Caption output has unconfigured files; use a new --output-dir.")
        records = load_captions(output / "captions.jsonl", rows)
        pending = [row for row in requested if row["sample_id"] not in records]
        # A complete resume needs neither a model load nor a snapshot download.
        if pending:
            snapshot = snapshot_resolver(args.model, existing["resolved_revision"] if existing else args.revision,
                                         args.offline)
            config = {**settings, "resolved_revision": snapshot["resolved_revision"],
                      "artifact_sha256": snapshot["artifact_sha256"]}
            if existing is not None and existing != config:
                raise ValueError("BLIP checkpoint files changed; use a new --output-dir.")
            if existing is None:
                atomic_json(config_path, config)
        encoder = None
        started = time.monotonic()

        def save():
            ordered = [records[r["sample_id"]] for r in rows if r["sample_id"] in records]
            atomic_bytes(output / "captions.jsonl", jsonl_bytes(ordered))
            counts = Counter(r["blip_caption"] for r in ordered)
            audit = [{**r, "caption_characters": len(r["blip_caption"]),
                      "same_caption_count": counts[r["blip_caption"]]} for r in ordered]
            atomic_bytes(output / "caption_audit.csv", csv_bytes(audit))
            atomic_json(output / "status.json", {
                "n_expected": len(rows), "n_complete": len(ordered), "complete": len(ordered) == len(rows),
                "config_sha256": sha256_file(config_path),
                "captions_sha256": sha256_file(output / "captions.jsonl"),
                "n_hit_token_limit": sum(r["hit_token_limit"] for r in ordered),
                "n_unique_captions": len(counts),
            })

        try:
            for start in range(0, len(pending), args.batch_size):
                batch = pending[start:start + args.batch_size]
                if encoder is None:
                    encoder = encoder_factory(snapshot["path"], device, args.dtype, decoding)
                predictions = encoder.images([reference_image(Path(selection["source_dataset"]), r) for r in batch])
                if len(predictions) != len(batch):
                    raise ValueError("BLIP returned a different number of captions than images.")
                completed = []
                for row, prediction in zip(batch, predictions):
                    text = prediction["blip_caption"]
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError(f"Empty BLIP caption: {row['sample_id']}")
                    completed.append({"sample_id": row["sample_id"], "base_prompt_id": int(row["base_prompt_id"]),
                                      "image_path": row["image_path"], "image_sha256": row["sha256"],
                                      "original_caption": row["caption"], **prediction, "status": "ok"})
                records.update({r["sample_id"]: r for r in completed})
                save()
                print(f"Captions: {len(records)}/{len(rows)}; elapsed {time.monotonic() - started:.1f}s", flush=True)
            save()
        except (Exception, KeyboardInterrupt) as error:
            save()
            atomic_json(output / "run_error.json", {"error": str(error), "type": type(error).__name__,
                                                    "n_complete": len(records)})
            raise
    return records


if __name__ == "__main__":
    caption(parse_args())
