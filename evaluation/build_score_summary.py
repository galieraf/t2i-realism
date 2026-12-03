#!/usr/bin/env python3
"""Summarize the thesis evaluation scores and effect sizes from saved CSVs."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
from evaluate_clip_correspondence import paired_report_scores
from image_scoring_utils import paired_score_deltas

GENERATORS = ("SD1.4_prompt_v2", "SD3.5_prompt_v2", "FLUX.2_klein_9B_prompt_v2")
MODIFIERS = ("none", "detail_quality", "lighting", "photographic_style",
             "human_anatomy", "filename_cue", "photographic_imperfections")
METRICS = {
    "clip_sim_base": ("CLIP correspondence", "Base prompt"),
    "clip_sim_full": ("CLIP correspondence", "Full prompt"),
    "fg_iaa_score": ("FG-IAA", "Solo"),
    "fg_pairwise": ("FG-IAA", "Pairwise"),
    "hps_base_prompt": ("HPSv3", "Base prompt"),
    "hps_full_prompt": ("HPSv3", "Full prompt"),
    "aesthetic_score": ("LAION aesthetics", "Image only"),
    **{f"m3_{aspect}_{mode}": (f"M3 {aspect}", mode.replace("_", " ").capitalize())
       for aspect in ("quality", "correspondence", "authenticity")
       for mode in ("base_prompt", "full_prompt")},
}


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def collect_scores(scores_root):
    means, deltas, sources = [], [], []
    for relative in ["laion_aesthetic_v1", "fg_iaa", "hps_v3"] + [
        f"m3_agiqa_jobs/{mode}/{aspect}" for mode in ("base_prompt", "full_prompts")
        for aspect in ("quality", "correspondence", "authenticity")
    ]:
        for filename, target in [("mean_scores.csv", means), ("mean_deltas.csv", deltas)]:
            path = scores_root / relative / filename
            target.extend(read_csv(path))
            sources.append(path)

    # Rebuild the paired statistics from the original CLIP per-image schema.
    path = scores_root / "clip_correspondence/per_image_scores.csv"
    frame = paired_report_scores(pd.read_csv(path))
    keys = ["generator", "model", "modifier_name"]
    columns = ["clip_sim_base", "clip_sim_full"]
    for group_keys, group in frame.groupby(keys):
        for metric in columns:
            values = group[metric]
            means.append(dict(zip(keys, group_keys),
                              metric=metric, count=len(values), mean_score=values.mean()))
    pairs = paired_score_deltas(frame, columns)
    pair_keys = [*keys, "metric"]
    for group_keys, group in pairs.groupby(pair_keys):
        deltas.append(dict(zip(pair_keys, group_keys),
                           pair_count=len(group), mean_delta=group.delta.mean()))
    sources.append(path)

    path = scores_root / "fg_iaa/pairwise/pair_summary.csv"
    deltas.extend({**row, "metric": "fg_pairwise"} for row in read_csv(path))
    sources.append(path)
    return means, deltas, sources


def main():
    means, deltas, sources = collect_scores(ROOT / "outputs/image_scores")
    mean_index = {(r["generator"], r["metric"], r["modifier_name"]): r for r in means}
    delta_index = {(r["generator"], r["metric"], r["modifier_name"]): r for r in deltas}
    expected = {(g, m, c) for g in GENERATORS for m in METRICS for c in MODIFIERS[1:]}
    if len(delta_index) != len(deltas) or set(delta_index) != expected:
        raise ValueError("Missing or duplicate paired deltas in the thesis score inputs")
    if any(int(row["pair_count"]) != 5000 for row in deltas):
        raise ValueError("Expected 5,000 matched pairs per modifier, generator, and metric")

    records, effects = [], []
    for metric, (evaluator, protocol) in METRICS.items():
        for generator in GENERATORS:
            local = [delta_index[(generator, metric, modifier)] for modifier in MODIFIERS[1:]]
            best = max(local, key=lambda row: float(row["mean_delta"]))
            worst = min(local, key=lambda row: float(row["mean_delta"]))
            strongest = max(local, key=lambda row: abs(float(row["mean_delta"])))
            best_category = best["modifier_name"] if float(best["mean_delta"]) > 0 else None

            for category in MODIFIERS:
                key = (generator, metric, category)
                if metric == "fg_pairwise":
                    if category == "none":
                        continue
                    row = delta_index[key]
                    baseline, modified = float(row["mean_baseline_score"]), float(row["mean_modified_score"])
                    delta, count = float(row["mean_delta"]), int(row["pair_count"])
                else:
                    baseline = float(mean_index[(generator, metric, "none")]["mean_score"])
                    row = mean_index[key]
                    modified, count = float(row["mean_score"]), int(row["count"])
                    delta = 0.0 if category == "none" else float(delta_index[key]["mean_delta"])
                if count != 5000 or not all(math.isfinite(value) for value in (baseline, modified, delta)):
                    raise ValueError(f"Invalid summary for {key}")
                if not math.isclose(modified - baseline, delta, abs_tol=1e-9):
                    raise ValueError(f"Inconsistent summary for {key}")
                records.append(dict(generator=generator, evaluator=evaluator, protocol=protocol,
                                    metric=metric, modifier_name=category, mean_baseline=baseline,
                                    mean_score=modified, mean_delta=delta, count=count,
                                    largest_positive=category == best_category))

            effects.append(dict(generator=generator, evaluator=evaluator, protocol=protocol, metric=metric,
                                largest_positive_modifier=best_category or "",
                                largest_positive_delta=float(best["mean_delta"]) if best_category else "",
                                minimum_modifier=worst["modifier_name"], minimum_delta=float(worst["mean_delta"]),
                                largest_absolute_modifier=strongest["modifier_name"],
                                largest_absolute_delta=float(strongest["mean_delta"])))

    out = ROOT / "reports/score_summary"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "score_tables.csv", records)
    write_csv(out / "effects_for_graphs.csv", effects)
    (out / "sources.json").write_text(json.dumps([
        {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for path in sources], indent=2) + "\n")
    print(f"Saved {len(records)} score rows and {len(effects)} effect selections to {out}")


if __name__ == "__main__":
    main()
