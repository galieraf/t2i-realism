#!/usr/bin/env python3
"""Freeze BLIP captions for exactly the photographs in an existing LAION experiment."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from blip_caption_data import DEFAULT_NAME, identity_hash, load_caption_run
from laion_face_experiment import (
    DEFAULT_EXPERIMENT, ROOT, atomic_json, build_prompt_files, csv_bytes, digest_bytes,
    directory_lock, json_bytes, load_experiment, project_path, sha256_file,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-experiment", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--captions-dir", type=Path, default=ROOT / "data/captions" / DEFAULT_NAME)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / DEFAULT_NAME)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def prepare(args):
    source, captions, output = map(project_path, (args.source_experiment, args.captions_dir, args.output_dir))
    parent, rows, _ = load_experiment(source)
    if parent.get("caption_provenance"):
        raise ValueError("The parent must be the original frozen LAION experiment.")
    parent_hash = sha256_file(source / "selection.json")
    config, records = load_caption_run(captions, parent_hash, rows)
    updated = [{**row, "original_caption": row["caption"], "caption_source": "blip",
                "caption": records[row["sample_id"]]["blip_caption"]} for row in rows]
    components = json.loads((source / "prompts/components.json").read_text(encoding="utf-8"))
    prompts = build_prompt_files(updated, components)
    extra = {"captioning/captions.jsonl": (captions / "captions.jsonl").read_bytes(),
             "captioning/run_config.json": (captions / "run_config.json").read_bytes(),
             "captioning/parent_selection.json": (source / "selection.json").read_bytes(),
             "captioning/parent_metadata.csv": (source / "metadata.csv").read_bytes()}
    provenance = {"source": "blip", "model": config["model"], "resolved_revision": config["resolved_revision"],
                  "parent_selection_sha256": parent_hash, "reference_identity_sha256": identity_hash(rows),
                  "artifact_sha256": {name: digest_bytes(data) for name, data in extra.items()}}
    if (output / "selection.json").exists():
        existing, _, _ = load_experiment(output)
        if existing.get("caption_provenance") != provenance:
            raise ValueError("Existing BLIP experiment has different inputs; use a new --output-dir.")
        print(f"Reusing frozen BLIP experiment: {output}")
        return
    print(f"BLIP experiment: {len(updated)} unchanged real IDs / {len(prompts['prompts/prompts_v2.json'])} prompts → {output}")
    if args.dry_run:
        return
    protected = [source.resolve(), captions.resolve(), Path(parent["source_dataset"]).resolve()]
    if any(output.resolve() == p or output.resolve().is_relative_to(p) for p in protected):
        raise ValueError("New experiment output overlaps its inputs.")
    with directory_lock(output, ".prepare.lock"):
        if any(p.name != ".prepare.lock" for p in output.iterdir()):
            raise ValueError("Selection directory is not empty; use a new --output-dir.")
        contents = {"kept_pool.jsonl": (source / "kept_pool.jsonl").read_bytes(),
                    "metadata.csv": csv_bytes(updated),
                    **{name: json_bytes(value) for name, value in prompts.items()}}
        selection = {**parent, "created_at": datetime.now(timezone.utc).isoformat(),
                     "selection_rule": "same_frozen_parent_ids_with_blip_captions",
                     "caption_processing": "BLIP image-only captions; modifiers appended with ', '.",
                     "caption_provenance": provenance,
                     "artifact_sha256": {name: digest_bytes(value) for name, value in contents.items()}}
        # Recheck producer files before committing a snapshot built from them.
        if (sha256_file(source / "selection.json") != parent_hash
                or sha256_file(captions / "run_config.json") != digest_bytes(extra["captioning/run_config.json"])
                or sha256_file(captions / "captions.jsonl") != digest_bytes(extra["captioning/captions.jsonl"])):
            raise ValueError("Caption/parent inputs changed during preparation; retry after captioning finishes.")
        for name, content in {**contents, **extra}.items():
            path = output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        atomic_json(output / "selection.json", selection)
    load_experiment(output)
    return selection


if __name__ == "__main__":
    prepare(parse_args())
