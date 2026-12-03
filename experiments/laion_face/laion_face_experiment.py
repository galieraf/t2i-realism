"""Shared storage and validation for manually selected LAION-Face experiments."""
from __future__ import annotations

from contextlib import contextmanager
import csv
import fcntl
import hashlib
import io
import json
from pathlib import Path

from prepare_laion_face import atomic_json, load_module, sha256_file

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXPERIMENT = ROOT / "data/laion_face_keep1k_v1"
ARTIFACTS = (
    "kept_pool.jsonl", "metadata.csv", "prompts/base_prompts.json",
    "prompts/prompts_v2.json", "prompts/prompt_splits_v2.json", "prompts/components.json",
)
MODELS = {
    "SD1.4": {"folder": "SD1.4_prompt_v2", "steps": 50, "guidance": 7.5,
               "dtype": "float16", "offload": False,
               "tokenizers": [("tokenizer", 77, "CLIPTokenizer")]},
    "SD3.5": {"folder": "SD3.5_prompt_v2", "steps": 40, "guidance": 4.5,
               "dtype": "bfloat16", "offload": False,
               "tokenizers": [("tokenizer", 77, "CLIPTokenizer"), ("tokenizer_2", 77, "CLIPTokenizer"),
                              ("tokenizer_3", 256, "T5TokenizerFast")]},
    "FLUX.2_klein_9B": {"folder": "FLUX.2_klein_9B_prompt_v2", "steps": 4, "guidance": 1.0,
                         "dtype": "bfloat16", "offload": True,
                         "tokenizers": [("tokenizer", 512, "Qwen2TokenizerFast")]},
}


def project_path(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def read_csv(path):
    csv.field_size_limit(16 * 1024 * 1024)
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def csv_bytes(rows):
    buffer = io.StringIO(newline="")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict))
                         else value for key, value in row.items()})
    return buffer.getvalue().encode("utf-8")


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


@contextmanager
def directory_lock(directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / name).open("a") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another process is using {directory}") from error
        yield


def build_prompt_files(rows, components):
    builder = load_module("laion_experiment_prompt_builder",
                          ROOT / "generation/SD3.5_prompt_v2/prepare_prompts.py")
    modifiers = builder.validate_components(components)
    if any(c["name"] == "none" for c in modifiers):
        raise ValueError("The modifier name 'none' is reserved for the baseline.")
    base = [{"prompt_id": int(row["base_prompt_id"]), "base_prompt": row["caption"],
             "sample_id": row["sample_id"], "reference_image_path": row["image_path"]} for row in rows]
    prompts = builder.build_prompts(builder.validate_base_prompts(base), modifiers)
    by_id = {int(row["base_prompt_id"]): row for row in rows}
    for prompt in prompts:
        row = by_id[prompt["base_prompt_id"]]
        # The old builder trims captions; this experiment preserves the original TEXT verbatim.
        prompt["base_prompt"] = row["caption"]
        prompt["prompt"] = row["caption"] + (
            "" if prompt["modifier_name"] == "none" else ", " + prompt["modifier_text"])
        prompt["sample_id"] = row["sample_id"]
        prompt["reference_image_path"] = row["image_path"]
    return {
        "prompts/base_prompts.json": base,
        "prompts/prompts_v2.json": prompts,
        "prompts/prompt_splits_v2.json": {str(p["prompt_id"]): "test" for p in prompts},
        "prompts/components.json": components,
    }


def reference_image(source_dataset, row):
    relative = Path(row["image_path"])
    if relative.is_absolute():
        raise ValueError(f"Expected an image path relative to the source dataset: {relative}")
    image = (source_dataset / relative).resolve(strict=True)
    if not image.is_relative_to(source_dataset.resolve()):
        raise ValueError(f"Image escapes source dataset: {relative}")
    return image


def validate_references(rows, source_dataset, verify_images=True):
    ids, sample_ids = set(), set()
    for row in rows:
        base_id, sid = int(row["base_prompt_id"]), row["sample_id"]
        if base_id < 0 or base_id in ids or not sid or sid in sample_ids:
            raise ValueError("Reference IDs must be nonnegative and unique; sample IDs must be unique.")
        if not isinstance(row["caption"], str) or not row["caption"].strip():
            raise ValueError(f"Empty reference caption: {sid}")
        if row.get("review_decision", "keep") != "keep":
            raise ValueError(f"Reference is not marked keep: {sid}")
        ids.add(base_id)
        sample_ids.add(sid)
        image = reference_image(source_dataset, row)
        if verify_images and sha256_file(image) != row["sha256"]:
            raise ValueError(f"Reference image changed: {image}")


def load_experiment(directory, verify_images=True):
    directory = Path(directory)
    selection = json.loads((directory / "selection.json").read_text(encoding="utf-8"))
    if selection.get("schema_version") != 1:
        raise ValueError("Unsupported LAION-Face selection version.")
    if set(selection["artifact_sha256"]) != set(ARTIFACTS):
        raise ValueError("Incomplete selection artifact manifest.")
    for name in ARTIFACTS:
        if sha256_file(directory / name) != selection["artifact_sha256"][name]:
            raise ValueError(f"Selection artifact changed: {name}")
    rows = read_csv(directory / "metadata.csv")
    if not rows or len(rows) != selection["n_selected"]:
        raise ValueError("Selected reference count is inconsistent.")
    if [r["sample_id"] for r in rows] != selection["selected_sample_ids"]:
        raise ValueError("Selected sample order is inconsistent.")
    source = Path(selection["source_dataset"])
    validate_references(rows, source, verify_images)
    components = json.loads((directory / "prompts/components.json").read_text(encoding="utf-8"))
    expected = build_prompt_files(rows, components)
    for name, content in expected.items():
        if json.loads((directory / name).read_text(encoding="utf-8")) != content:
            raise ValueError(f"Prompts do not match the selected captions/components: {name}")
    if "caption_provenance" in selection:
        from blip_caption_data import validate_caption_provenance

        validate_caption_provenance(directory, selection, rows)
    return selection, rows, expected["prompts/prompts_v2.json"]


def validate_generated_rows(rows, prompts, model, seed_offset, fieldnames=None):
    """Validate even partial metadata before reusing a generation directory."""
    expected = {int(p["prompt_id"]): p for p in prompts}
    seen = set()
    for row in rows:
        if fieldnames and set(row) != set(fieldnames):
            raise ValueError("Unexpected generation metadata columns.")
        prompt_id = int(row["prompt_id"])
        prompt = expected.get(prompt_id)
        if prompt is None:
            raise ValueError(f"Unknown generated prompt ID: {prompt_id}")
        seed = int(prompt["base_prompt_id"]) + seed_offset
        expected_path = f"images/p{prompt_id:04d}_s{seed:04d}.png"
        if prompt_id in seen:
            raise ValueError(f"Duplicate generated prompt ID: {prompt_id}")
        seen.add(prompt_id)
        if (row["model"] != model or int(row["seed"]) != seed or row["split"] != "test"
                or row["image_path"] != expected_path):
            raise ValueError(f"Generated model/seed/split/path mismatch: {prompt_id}")
        for key in ("base_prompt_id", "base_prompt", "modifier_name", "modifier_text", "prompt"):
            if str(row[key]) != str(prompt[key]):
                raise ValueError(f"Generated prompt mismatch ({key}): {prompt_id}")
