#!/usr/bin/env python3
"""Export thesis tables from saved evaluator summaries, without inference."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import zipfile
from pathlib import Path

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from build_supervisor_report import ROOT, GENERATORS, METRICS, collect, collect_plots

LABELS = {
    "none": "No modifier",
    "detail_quality": "Detail and quality",
    "lighting": "Lighting",
    "photographic_style": "Photographic style",
    "human_anatomy": "Human anatomy",
    "filename_cue": "Filename cue",
    "photographic_imperfections": "Photographic imperfections",
}
ORDER = ["clip_sim_base", "clip_sim_full", "fg_iaa_score", "fg_pairwise",
         "hps_base_prompt", "hps_full_prompt", "aesthetic_score"] + [
    f"m3_{aspect}_{mode}_prompt" for aspect in ("quality", "correspondence", "authenticity")
    for mode in ("base", "full")]


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    out = ROOT / "reports/score_summary"
    out.mkdir(parents=True, exist_ok=True)
    scores = ROOT / "outputs/image_scores"
    classifier = ROOT / "outputs/20260913_191522"
    means, deltas, _, sources = collect(scores, classifier)
    plots = collect_plots(scores, classifier)
    mean_index = {(r["generator"], r["metric"], r["modifier_name"]): r for r in means}
    delta_index = {(r["generator"], r["metric"], r["modifier_name"]): r for r in deltas}
    expected = {(g, m, c) for g in GENERATORS for m in ORDER for c in LABELS if c != "none"}
    assert len(delta_index) == len(deltas) == len(expected) and set(delta_index) == expected
    assert all(int(row["pair_count"]) == 5000 for row in deltas)
    records, effects = [], []
    intro = ["# Mean image scores and paired changes", "",
             "Results use the complete dataset: 5000 images per category and generator, and 5000 matched pairs per modifier (1000 scenes × 5 seeds). Training, validation, and test splits are pooled. The random samples in the image matrices are not used to calculate these results.", "",
             "Δ = modified-image score − baseline-image score for the same generator, scene, and seed. Tables report mean scores and mean paired deltas. Values are rounded to four decimal places for display only.", "",
             "Base: the evaluator receives the common base prompt. Full: the evaluator receives each image's actual generation prompt, including its modifier. Use Base to compare modifier effects while keeping the evaluator's text fixed; Full is reported separately.", "",
             "M3 quality, correspondence, and authenticity are separate aspects. FG-IAA solo and pairwise are separate protocols. In pairwise mode, the baseline score depends on the comparison image, so the baseline mean is reported separately for each modifier; there is no single no-modifier row.", "",
             "A positive delta means an increase in the corresponding score. Methods use different scales: delta magnitudes must not be compared or averaged across methods. The largest observed increase does not establish statistical significance.", "",
             "Bold indicates the largest positive mean delta among the six modifiers for a given generator, metric, and protocol. The no-modifier row has a delta of zero by definition.", ""]
    markdown = intro.copy()
    effect_md = ["# Plot selection based on mean paired deltas", "",
                 "Selections are made separately within each generator, method, and protocol using unrounded values. The largest positive effect is the maximum Δ > 0; the largest absolute change is the maximum |Δ|. This is a descriptive selection without statistical significance testing.", ""]
    with PdfPages(out / "score_tables.pdf") as pdf:
        for metric in ORDER:
            evaluator, protocol = METRICS[metric]
            title = f"{evaluator} — {protocol}"
            markdown.extend([f"## {title}", ""])
            figure = Figure(figsize=(8.27, 11.69), facecolor="white")
            figure.text(.06, .96, title, fontsize=16, weight="bold", va="top")
            figure.text(.06, .923, "5000 matched pairs per modifier; Δ = modified score − baseline score.\nMeans pool all splits. Bold: largest positive mean Δ within each generator.", fontsize=9, va="top")
            for gi, (generator, name) in enumerate(GENERATORS.items()):
                local = [delta_index[(generator, metric, c)] for c in LABELS if c != "none"]
                best = max(local, key=lambda r: float(r["mean_delta"]))
                worst = min(local, key=lambda r: float(r["mean_delta"]))
                strongest = max(local, key=lambda r: abs(float(r["mean_delta"])))
                best_category = best["modifier_name"] if float(best["mean_delta"]) > 0 else None
                block = []
                for category in LABELS:
                    if metric == "fg_pairwise" and category == "none":
                        continue
                    key = (generator, metric, category)
                    if metric == "fg_pairwise":
                        row = delta_index[key]
                        baseline, modified = float(row["mean_baseline_score"]), float(row["mean_modified_score"])
                        delta, count = float(row["mean_delta"]), int(row["pair_count"])
                    else:
                        baseline = float(mean_index[(generator, metric, "none")]["mean_score"])
                        row = mean_index[key]
                        modified, count = float(row["mean_score"]), int(row["count"])
                        delta = 0.0 if category == "none" else float(delta_index[key]["mean_delta"])
                    assert count == 5000 and all(math.isfinite(v) for v in (baseline, modified, delta))
                    assert math.isclose(modified - baseline, delta, abs_tol=1e-9)
                    record = dict(generator=generator, evaluator=evaluator, protocol=protocol,
                                  metric=metric, modifier_name=category, mean_baseline=baseline,
                                  mean_score=modified, mean_delta=delta, count=count,
                                  largest_positive=category == best_category)
                    records.append(record)
                    block.append(record)
                markdown.extend([f"### {name}", "", "| Modifier | Baseline mean | Modified mean | Mean Δ |",
                                 "|---|---:|---:|---:|"])
                for r in block:
                    value = f"{r['mean_delta']:+.4f}"
                    if r["largest_positive"]:
                        value = f"**{value}**"
                    markdown.append(f"| {LABELS[r['modifier_name']]} | {r['mean_baseline']:.4f} | {r['mean_score']:.4f} | {value} |")
                markdown.append("")
                top = .865 - gi * .267
                figure.text(.06, top, name, fontsize=12, weight="bold", va="top")
                ax = figure.add_axes((.06, top - .235, .88, .205))
                ax.set_axis_off()
                table = ax.table(cellText=[[LABELS[r["modifier_name"]], f"{r['mean_baseline']:.4f}",
                                           f"{r['mean_score']:.4f}", f"{r['mean_delta']:+.4f}"] for r in block],
                                 colLabels=["Modifier", "Baseline mean", "Modified mean", "Mean Δ"],
                                 colWidths=[.46, .18, .18, .18], cellLoc="right", bbox=[0, 0, 1, 1])
                table.auto_set_font_size(False)
                table.set_fontsize(9)
                for (row, col), cell in table.get_celld().items():
                    cell.set_edgecolor("#c5c5c5")
                    cell.set_linewidth(.4)
                    if row == 0:
                        cell.set_facecolor("#eeeeee")
                        cell.set_text_props(weight="bold")
                    if col == 0:
                        cell.set_text_props(ha="left")
                    if row > 0 and block[row - 1]["largest_positive"] and col == 3:
                        cell.set_text_props(weight="bold")
                effect = dict(generator=generator, evaluator=evaluator, protocol=protocol, metric=metric,
                              largest_positive_modifier=best_category or "", largest_positive_delta=float(best["mean_delta"]) if best_category else "",
                              minimum_modifier=worst["modifier_name"], minimum_delta=float(worst["mean_delta"]),
                              largest_absolute_modifier=strongest["modifier_name"], largest_absolute_delta=float(strongest["mean_delta"]))
                effect_md.extend([f"## {name} — {title}", ""])
                for kind, selected in [("Largest positive effect", best if best_category else None),
                                       ("Largest absolute change", strongest)]:
                    if selected is None:
                        effect_md.append(f"- {kind}: no positive mean deltas.")
                        continue
                    matches = [p for p in plots if p["generator"] == generator and p["evaluator"] == evaluator
                               and p["protocol"] == protocol and p["kind"] == "Paired change" and p["category"] == selected["modifier_name"]]
                    assert len(matches) == 1
                    path = matches[0]["path"]
                    plot_key = "positive_plot" if kind == "Largest positive effect" else "absolute_plot"
                    effect[plot_key] = str(path)
                    effect_md.append(f"- {kind}: {LABELS[selected['modifier_name']]} ({float(selected['mean_delta']):+.4f}). [Plot]({path})")
                effect_md.append("")
                effects.append(effect)
            figure.text(.06, .035, "Base/full and solo/pairwise are reported separately. Method notes: score_tables.md.", fontsize=8)
            pdf.savefig(figure)
            if metric == ORDER[0]:
                figure.savefig(out / "table_preview.png", dpi=110)
            figure.clear()
    (out / "score_tables.md").write_text("\n".join(markdown) + "\n")
    (out / "effects_for_graphs.md").write_text("\n".join(effect_md) + "\n")
    write_csv(out / "score_tables.csv", records)
    # A missing positive winner can omit positive_plot.
    for effect in effects:
        effect.setdefault("positive_plot", "")
    write_csv(out / "effects_for_graphs.csv", effects)
    sources = [p for p in sources if p.name != "classifier_results_summary.csv"]
    (out / "sources.json").write_text(json.dumps([
        {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        for p in sources], indent=2) + "\n")
    files = sorted(out.glob("*"))
    with zipfile.ZipFile(out / "score_summary.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            if path.suffix != ".zip":
                archive.write(path, path.name)
    print(f"Saved {len(records)} rows, {len(effects)} effect selections and {len(ORDER)} PDF pages to {out}")
    for metric in ORDER:
        base = next(e for e in effects if e["metric"] == metric and e["generator"] == "SD1.4_prompt_v2")
        print(metric, base["largest_positive_modifier"], base["largest_positive_delta"])


if __name__ == "__main__":
    main()
