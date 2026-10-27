"""Storage contracts for BLIP captions and derived frozen experiments (no ML imports)."""
from __future__ import annotations

import json
from pathlib import Path

from laion_face_experiment import digest_bytes, json_bytes, read_csv, sha256_file

DEFAULT_MODEL = "Salesforce/blip-image-captioning-base"
DEFAULT_NAME = "laion_face_keep1k_blip_base_v1"
PROVENANCE_FILES = (
    "captioning/captions.jsonl", "captioning/run_config.json",
    "captioning/parent_selection.json", "captioning/parent_metadata.csv",
)


def reference_identity(rows):
    """Photograph identity does not depend on its caption, or on an absolute root."""
    return [{"sample_id": row["sample_id"], "base_prompt_id": int(row["base_prompt_id"]),
             "image_path": row["image_path"], "sha256": row["sha256"]} for row in rows]


def identity_hash(rows):
    return digest_bytes(json_bytes(reference_identity(rows)))


def jsonl_bytes(rows):
    return b"".join((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
                    for row in rows)


def load_captions(path, references, require_complete=False):
    expected = {row["sample_id"]: row for row in references}
    records = {}
    path = Path(path)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            sid = record["sample_id"]
            if sid in records or sid not in expected:
                raise ValueError(f"Duplicate or unknown caption sample_id: {sid}")
            real = expected[sid]
            if (int(record["base_prompt_id"]) != int(real["base_prompt_id"])
                    or record["image_path"] != real["image_path"]
                    or record["image_sha256"] != real["sha256"]
                    or record["original_caption"] != real["caption"]):
                raise ValueError(f"Caption identity/source mismatch: {sid}")
            if (record.get("status") != "ok" or not isinstance(record.get("blip_caption"), str)
                    or not record["blip_caption"].strip()):
                raise ValueError(f"Empty or unsuccessful BLIP caption: {sid}")
            records[sid] = record
    if require_complete and set(records) != set(expected):
        raise ValueError(f"Incomplete BLIP captions: {len(records)}/{len(expected)}; finish captioning first.")
    return records


def validate_caption_config(config, parent_hash, references):
    if (config.get("schema_version") != 1 or config.get("caption_source") != "blip"
            or config.get("reference_selection_sha256") != parent_hash
            or config.get("reference_identity_sha256") != identity_hash(references)
            or config.get("text_prefix") != ""):
        raise ValueError("Caption config does not match the parent selection/image identities.")


def load_caption_run(directory, parent_hash, references):
    directory = Path(directory)
    config_path = directory / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate_caption_config(config, parent_hash, references)
    records = load_captions(directory / "captions.jsonl", references, require_complete=True)
    status = json.loads((directory / "status.json").read_text(encoding="utf-8"))
    if (status.get("complete") is not True or status.get("config_sha256") != sha256_file(config_path)
            or status.get("captions_sha256") != sha256_file(directory / "captions.jsonl")):
        raise ValueError("Caption run is not committed as complete; resume the captioning command.")
    return config, records


def validate_caption_provenance(directory, selection, rows):
    """Validate a self-contained parent snapshot; its original directory may move."""
    provenance = selection["caption_provenance"]
    if provenance.get("source") != "blip" or set(provenance["artifact_sha256"]) != set(PROVENANCE_FILES):
        raise ValueError("Incomplete BLIP caption provenance.")
    for name in PROVENANCE_FILES:
        if sha256_file(directory / name) != provenance["artifact_sha256"][name]:
            raise ValueError(f"Caption provenance artifact changed: {name}")
    parent_file = directory / "captioning/parent_selection.json"
    parent = json.loads(parent_file.read_text(encoding="utf-8"))
    parent_rows = read_csv(directory / "captioning/parent_metadata.csv")
    if (sha256_file(parent_file) != provenance["parent_selection_sha256"]
            or sha256_file(directory / "captioning/parent_metadata.csv") != parent["artifact_sha256"]["metadata.csv"]
            or parent["source_dataset"] != selection["source_dataset"]
            or reference_identity(rows) != reference_identity(parent_rows)
            or parent["selected_sample_ids"] != selection["selected_sample_ids"]
            or parent["artifact_sha256"]["prompts/components.json"]
                != selection["artifact_sha256"]["prompts/components.json"]
            or parent["artifact_sha256"]["kept_pool.jsonl"] != selection["artifact_sha256"]["kept_pool.jsonl"]
            or identity_hash(rows) != provenance["reference_identity_sha256"]):
        raise ValueError("BLIP experiment does not preserve its parent photograph selection.")
    config = json.loads((directory / "captioning/run_config.json").read_text(encoding="utf-8"))
    validate_caption_config(config, provenance["parent_selection_sha256"], parent_rows)
    if (config["model"] != provenance["model"]
            or config["resolved_revision"] != provenance["resolved_revision"]):
        raise ValueError("Caption model/revision differs from frozen provenance.")
    captions = load_captions(directory / "captioning/captions.jsonl", parent_rows, require_complete=True)
    for row, original in zip(rows, parent_rows):
        if (row.get("caption_source") != "blip" or row.get("original_caption") != original["caption"]
                or row["caption"] != captions[row["sample_id"]]["blip_caption"]):
            raise ValueError(f"Frozen BLIP caption/source mismatch: {row['sample_id']}")
