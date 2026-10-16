"""Freeze the first N manually kept LAION-Face records in source metadata order."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from laion_face_experiment import (
    DEFAULT_EXPERIMENT, ROOT, atomic_json, build_prompt_files, csv_bytes, digest_bytes,
    directory_lock, json_bytes, load_experiment, project_path, read_csv,
    sha256_file, validate_references,
)


def kept_records(dataset, review_db):
    rows = read_csv(dataset / "metadata.csv")
    db = sqlite3.connect(review_db.as_uri() + "?mode=ro", uri=True)
    try:
        reviews = {
            row[0]: dict(review_decision="keep", review_note=row[1], review_tags=json.loads(row[2]),
                         review_revision=row[3], review_updated_at=row[4])
            for row in db.execute(
                "SELECT sample_id, note, tags, revision, updated_at FROM reviews "
                "WHERE dataset=? AND decision='keep'", (str(dataset),))
        }
    finally:
        db.close()
    missing = set(reviews) - {row["sample_id"] for row in rows}
    if missing:
        raise ValueError(f"Kept IDs missing from source metadata: {sorted(missing)[:10]}")
    kept = []
    for row in rows:
        if row["sample_id"] in reviews:
            record = {**row, **reviews[row["sample_id"]]}
            if isinstance(record.get("faces"), str) and record["faces"]:
                record["faces"] = json.loads(record["faces"])
            kept.append(record)
    return kept


def prepare(args):
    dataset = project_path(args.dataset).resolve(strict=True)
    review_db = project_path(args.review_db).resolve(strict=True)
    components_path = project_path(args.components)
    output = project_path(args.output_dir)
    components = json.loads(components_path.read_text(encoding="utf-8"))
    if (output / "selection.json").exists():
        selection, rows, prompts = load_experiment(output)
        if (selection["n_selected"] != args.count or selection["source_dataset"] != str(dataset)
                or selection["source_review_db"] != str(review_db)
                or json.loads((output / "prompts/components.json").read_text()) != components):
            raise ValueError("Existing selection has different settings; use a new --output-dir.")
        print(f"Reusing frozen selection: {len(rows)} references / {len(prompts)} prompts in {output}")
        return
    source_metadata_hash = sha256_file(dataset / "metadata.csv")
    kept = kept_records(dataset, review_db)
    if len(kept) < args.count:
        raise ValueError(f"Need {args.count} keep records; found {len(kept)}.")
    selected = kept[:args.count]
    validate_references(selected, dataset)
    if sha256_file(dataset / "metadata.csv") != source_metadata_hash:
        raise ValueError("Source metadata changed during preparation; retry when the downloader has stopped.")
    prompt_files = build_prompt_files(selected, components)
    print(f"Keep records: {len(kept)}; selected first {len(selected)} in source metadata order.")
    print(f"Prompts: {len(prompt_files['prompts/prompts_v2.json'])}; output: {output}")
    if args.dry_run:
        return
    with directory_lock(output, ".prepare.lock"):
        if any(p.name != ".prepare.lock" for p in output.iterdir()):
            raise ValueError("Selection directory is not empty; use a new --output-dir.")
        contents = {
            "kept_pool.jsonl": b"".join((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                                      .encode("utf-8") for row in kept),
            "metadata.csv": csv_bytes(selected),
            **{name: json_bytes(value) for name, value in prompt_files.items()},
        }
        selection = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "selection_rule": "first_keep_in_source_metadata_order",
            "source_dataset": str(dataset),
            "source_review_db": str(review_db),
            "source_metadata_sha256": source_metadata_hash,
            "n_kept": len(kept), "n_selected": len(selected),
            "selected_sample_ids": [r["sample_id"] for r in selected],
            "image_path_base": "source_dataset",
            "caption_processing": "Original captions preserved verbatim; modifiers appended with ', '.",
            "artifact_sha256": {name: digest_bytes(value) for name, value in contents.items()},
        }
        for name, value in contents.items():
            path = output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value)
        # Commit marker is written last. Incomplete directories are never used for generation.
        atomic_json(output / "selection.json", selection)
    print(f"Saved {len(selected)} references and their prompts. Source images were read in place.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/laion_face")
    parser.add_argument("--review-db", type=Path, default=ROOT / "data/laion_face_reviews.sqlite3")
    parser.add_argument("--components", type=Path, default=ROOT / "data/prompts/prompt_components_v2.json")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--dry-run", action="store_true", help="Validate selection and image hashes without writing.")
    args = parser.parse_args(argv)
    if args.count < 1:
        parser.error("--count must be positive")
    return args


if __name__ == "__main__":
    prepare(parse_args())
