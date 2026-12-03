"""Calculate agreement and response totals from a frozen pilot snapshot."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

GENERATORS = ("FLUX.2_klein_9B", "SD3.5", "SD1.4")
METRICS = {
    "quality": ("fg_iaa_pairwise", "hps_v3_base", "laion_aesthetic", "m3_quality_base"),
    "correspondence": ("clip_base", "m3_correspondence_base", "hps_v3_base"),
}
RESPONSE_FIELDS = {
    "quality": "modified_win",
    "correspondence": "modified_win",
    "real_photo": "real_correct",
    "attention": "attention_pass",
}


def human_totals(rows):
    totals = {}
    for criterion, field in RESPONSE_FIELDS.items():
        values = [row[field] for row in rows if row["criterion"] == criterion and row[field] != ""]
        positive = sum(value == "True" for value in values) if field == "attention_pass" else sum(map(int, values))
        count = len(values)
        totals[criterion] = {"positive": positive, "n": count, "percent": 100 * positive / count if count else None}
    return totals


def agreement(rows, metric, scores):
    wins, count, ties, missing = 0, 0, 0, 0
    for row in rows:
        metric_row = scores.get((row["pair_id"], metric))
        if metric_row is None or metric_row["status"] != "ok":
            missing += 1
            continue
        delta = float(metric_row["delta"])
        if delta == 0:
            ties += 1
            continue
        count += 1
        wins += (delta > 0) == bool(int(row["modified_win"]))
    return wins, count, ties, missing


def summarize(root):
    response_file = root / "responses.json"
    metric_file = root / "metric_snapshot/pair_metrics.csv"
    data = json.loads(response_file.read_text())
    with (root / "tables/responses.csv").open(newline="") as stream:
        completed = [row for row in csv.DictReader(stream) if row["complete"] == "True"]
    with metric_file.open(newline="") as stream:
        scores = {(row["pair_id"], row["metric"]): row for row in csv.DictReader(stream)}

    frozen = json.loads(data["manifests"][0]["content"])
    if frozen != json.loads((root / "metric_snapshot/sample_manifest.json").read_text()):
        raise ValueError("The metric snapshot differs from the response manifest")
    if any(attempt["sample_version"] != frozen["sample_version"] for attempt in data["attempts"]):
        raise ValueError("All attempts must use the frozen sample version")

    attempts = [a for a in data["attempts"] if json.loads(a["state"])["completedAt"]]
    first = {}
    for attempt in sorted(attempts, key=lambda a: (a["created"], a["number"])):
        first.setdefault(attempt["participant"], attempt["id"])
    first_ids = set(first.values())
    first_rows = [row for row in completed if row["attempt_id"] in first_ids]
    passed_ids = {row["attempt_id"] for row in first_rows
                  if row["criterion"] == "attention" and row["attention_pass"] == "True"}
    passed = [row for row in first_rows if row["attempt_id"] in passed_ids]
    versions = Counter(json.loads(event["payload"]).get("instructionVersion", "unversioned")
                       for event in data["events"])

    aggregates = []
    for criterion, metrics in METRICS.items():
        for metric in metrics:
            for generator in (None, *GENERATORS):
                rows = [row for row in completed if row["criterion"] == criterion
                        and (generator is None or row["generator"] == generator)]
                wins, count, ties, missing = agreement(rows, metric, scores)
                aggregates.append({
                    "criterion": criterion, "generator": generator or "ALL", "metric": metric,
                    "agreement": wins, "n": count, "percent": 100 * wins / count if count else None,
                    "ties": ties, "missing": missing,
                })

    with (root / "metric_agreement_aggregated.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(aggregates[0]))
        writer.writeheader()
        writer.writerows(aggregates)
    summary = {
        "snapshot": root.name,
        "sample_version": frozen["sample_version"],
        "attempts": len(data["attempts"]),
        "completed": len(attempts),
        "completed_browser_ids": len(first),
        "instruction_versions": dict(versions),
        "response_export_sha256": sha256(response_file.read_bytes()).hexdigest(),
        "metric_table_sha256": sha256(metric_file.read_bytes()).hexdigest(),
        "metric_aggregates": aggregates,
        "human_totals": human_totals(completed),
        "sensitivity": {
            "first_completed_per_browser": {"attempts": len(first_ids), "human_totals": human_totals(first_rows)},
            "first_completed_passing_attention": {"attempts": len(passed_ids), "human_totals": human_totals(passed)},
        },
    }
    (root / "report_data.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Wrote pilot agreement and response summaries to", root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    summarize(parser.parse_args().snapshot.resolve())
