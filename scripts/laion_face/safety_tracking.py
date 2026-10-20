"""Record pipeline NSFW flags without confusing missing flags with negative flags."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path

from PIL import Image

from laion_face_experiment import atomic_json, csv_bytes, sha256_file

BLOCKED_STATUSES = {"blocked", "legacy_black"}
STATUSES = BLOCKED_STATUSES | {"passed", "not_available", "disabled", "legacy_unrecorded"}
IDENTITY_FIELDS = ("image_path", "prompt_id", "base_prompt_id", "modifier_name", "seed", "model")


def load_events(output, repair=False):
    path = Path(output) / "safety_events.jsonl"
    records = {}
    if not path.exists():
        return records
    position = 0
    needs_newline = False
    with path.open("rb") as file:
        for line in file:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                if line.endswith(b"\n"):
                    raise ValueError(f"Corrupt safety event at byte {position}: {path}")
                # A killed writer may leave an incomplete final line.
                if repair:
                    with path.open("r+b") as writable:
                        writable.truncate(position)
                needs_newline = False
                break
            if record["status"] not in STATUSES:
                raise ValueError(f"Unknown safety status: {record['status']}")
            flag = record["nsfw_detected"]
            if flag is not None and not isinstance(flag, bool):
                raise ValueError("NSFW flags must be true, false, or null.")
            if ((record["status"] == "blocked" and flag is not True)
                    or (record["status"] == "passed" and flag is not False)
                    or (record["status"] not in {"blocked", "passed"} and flag is not None)):
                raise ValueError("Safety status does not match the recorded pipeline flag.")
            key = (int(record["prompt_id"]), int(record["seed"]), record["model"])
            records[key] = record
            position = file.tell()
            needs_newline = not line.endswith(b"\n")
    if repair and needs_newline:
        with path.open("ab") as file:
            file.write(b"\n")
    return records


def legacy_record(output, row):
    image = Path(output) / row["image_path"]
    with Image.open(image) as saved:
        black = all(lo == hi == 0 for lo, hi in saved.convert("RGB").getextrema())
    return {**{key: row[key] for key in IDENTITY_FIELDS}, "image_sha256": sha256_file(image),
            "nsfw_detected": None, "status": "legacy_black" if black else "legacy_unrecorded",
            "source": "legacy_pixel_check"}


def safety_snapshot(output, rows, records=None):
    """Read-only view, including explicit provenance for unrecorded old images."""
    records = load_events(output) if records is None else records
    result = []
    for row in rows:
        key = (int(row["prompt_id"]), int(row["seed"]), row["model"])
        record = records.get(key)
        if record is None:
            record = legacy_record(output, row)
        else:
            if any(str(record[field]) != str(row[field]) for field in IDENTITY_FIELDS):
                raise ValueError(f"Safety event does not match image metadata: {row['image_path']}")
            if sha256_file(Path(output) / row["image_path"]) != record["image_sha256"]:
                raise ValueError(f"Image changed after its safety flag was recorded: {row['image_path']}")
        result.append(record)
    return result


def summarize(records):
    counts = Counter(record["status"] for record in records)
    blocked = sum(counts[status] for status in BLOCKED_STATUSES)
    n = len(records)
    return {"n_images": n, "n_blocked_or_suspected": blocked,
            "blocked_or_suspected_fraction": blocked / n if n else None,
            "n_pipeline_blocked": counts["blocked"], "n_pipeline_passed": counts["passed"],
            "n_pipeline_checked": counts["blocked"] + counts["passed"],
            "pipeline_block_fraction": counts["blocked"] / (counts["blocked"] + counts["passed"])
                if counts["blocked"] + counts["passed"] else None,
            "n_legacy_black": counts["legacy_black"], "n_legacy_unrecorded": counts["legacy_unrecorded"],
            "n_no_pipeline_flag": counts["not_available"] + counts["disabled"],
            "n_safety_checker_disabled": counts["disabled"]}


class SafetyTracker:
    def __init__(self, output, safety_checker_disabled=False):
        self.output = Path(output)
        self.safety_checker_disabled = safety_checker_disabled
        self.records = load_events(self.output, repair=True)

    def append(self, record):
        with (self.output / "safety_events.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        self.records[(int(record["prompt_id"]), int(record["seed"]), record["model"])] = record

    def record(self, row, nsfw_detected):
        if self.safety_checker_disabled and nsfw_detected is not None:
            raise ValueError("A disabled safety checker unexpectedly returned an NSFW flag.")
        status = "not_available" if nsfw_detected is None else "blocked" if nsfw_detected else "passed"
        if self.safety_checker_disabled:
            status = "disabled"
        self.append({**{key: row[key] for key in IDENTITY_FIELDS},
                     "image_sha256": sha256_file(self.output / row["image_path"]),
                     "nsfw_detected": nsfw_detected,
                     "status": status,
                     "source": "pipeline_safety_checker_disabled" if self.safety_checker_disabled else "pipeline"})

    def report(self, rows, n_expected, variants):
        records = safety_snapshot(self.output, rows, self.records)
        for record in records:
            key = (int(record["prompt_id"]), int(record["seed"]), record["model"])
            if key not in self.records:
                self.append(record)
        temporary = self.output / "safety_flags.csv.tmp"
        if records:
            temporary.write_bytes(csv_bytes(records))
            temporary.replace(self.output / "safety_flags.csv")
        by_category = defaultdict(list)
        by_base = defaultdict(list)
        for record in records:
            by_category[record["modifier_name"]].append(record)
            by_base[int(record["base_prompt_id"])].append(record)
        blocked_bases = sorted({int(r["base_prompt_id"]) for r in records if r["status"] in BLOCKED_STATUSES})
        summary = {"schema_version": 1, "n_expected_images": n_expected, **summarize(records),
                   "n_base_groups_observed": len(by_base),
                   "n_complete_base_groups": sum(len(group) == variants for group in by_base.values()),
                   "n_groups_excluded_from_fid": len(blocked_bases), "excluded_base_prompt_ids": blocked_bases,
                   "excluded_observed_group_fraction": len(blocked_bases) / len(by_base) if by_base else None,
                   "by_category": {name: summarize(group) for name, group in sorted(by_category.items())},
                   "legacy_policy": "Old all-black PNGs are suspected blocks; missing original flags stay null."}
        atomic_json(self.output / "safety_summary.json", summary)
        return summary


def filter_blocked_groups(references, groups, records):
    """Apply one common retained reference set to the baseline and every modifier."""
    reasons = defaultdict(list)
    for record in records:
        if record["status"] in BLOCKED_STATUSES:
            reasons[int(record["base_prompt_id"])].append(record)
    retained = {base_id: row for base_id, row in references.items() if base_id not in reasons}
    filtered = {key: {base_id: path for base_id, path in images.items() if base_id in retained}
                for key, images in groups.items()}
    excluded = [{"base_prompt_id": base_id, "sample_id": references[base_id]["sample_id"],
                 "blocked_prompt_ids": [int(r["prompt_id"]) for r in items],
                 "blocked_categories": [r["modifier_name"] for r in items],
                 "blocked_models": [r["model"] for r in items],
                 "statuses": [r["status"] for r in items]}
                for base_id, items in sorted(reasons.items())]
    return retained, filtered, excluded
