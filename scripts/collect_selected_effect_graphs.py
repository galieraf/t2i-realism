#!/usr/bin/env python3
"""Copy original PDFs selected by the thesis score summary, without redrawing."""
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPACT_METRICS = {
    "clip_sim_full": "CLIP_Full",
    "fg_pairwise": "FG-IAA_Pairwise",
    "hps_full_prompt": "HPSv3_Full",
    "aesthetic_score": "LAION_Image-only",
    "m3_quality_full_prompt": "M3_Quality_Full",
    "m3_correspondence_full_prompt": "M3_Correspondence_Full",
    "m3_authenticity_full_prompt": "M3_Authenticity_Full",
}
SHORT_GENERATORS = {
    "SD1.4_prompt_v2": "SD1.4",
    "SD3.5_prompt_v2": "SD3.5",
    "FLUX.2_klein_9B_prompt_v2": "FLUX.2-klein-9B",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(compact=False, main_text=False):
    compact = compact or main_text
    selection_file = ROOT / "reports/score_summary/effects_for_graphs.csv"
    folder = "selected_effect_graphs_compact" if compact else "selected_effect_graphs"
    if main_text:
        folder = "main_text_graphs"
    out = ROOT / "reports" / folder
    with selection_file.open(encoding="utf-8-sig", newline="") as stream:
        effects = list(csv.DictReader(stream))
    if compact:
        effects = [e for e in effects if e["metric"] in COMPACT_METRICS]
        effects.sort(key=lambda e: (list(COMPACT_METRICS).index(e["metric"]),
                                    list(SHORT_GENERATORS).index(e["generator"])))
    if main_text:
        metrics = ["clip_sim_full", "fg_pairwise", "hps_full_prompt", "aesthetic_score",
                   "m3_authenticity_full_prompt"]
        effects = [max((e for e in effects if e["metric"] == metric),
                       key=lambda e: abs(float(e["largest_absolute_delta"])))
                   for metric in metrics]
    planned, records = {}, []
    for effect in effects:
        for selection, prefix in [("Largest positive effect", "positive"),
                                  ("Largest absolute change", "absolute")]:
            if compact and prefix != "absolute":
                continue
            plot = effect[f"{prefix}_plot"]
            if not plot:
                continue
            source = Path(plot).with_suffix(".pdf")
            if not source.is_file():
                raise FileNotFoundError(source)
            modifier_key = "largest_positive_modifier" if prefix == "positive" else "largest_absolute_modifier"
            delta_key = "largest_positive_delta" if prefix == "positive" else "largest_absolute_delta"
            modifier = effect[modifier_key]
            filename = f"{effect['generator']}__{effect['metric']}__{modifier}.pdf"
            if compact:
                change = "increase" if float(effect[delta_key]) > 0 else "decrease" if float(effect[delta_key]) < 0 else "unchanged"
                filename = (f"{len(records) + 1:02d}__{COMPACT_METRICS[effect['metric']]}"
                            f"__{SHORT_GENERATORS[effect['generator']]}__{modifier}"
                            f"__{change}_{abs(float(effect[delta_key])):.4f}.pdf")
            if filename in planned and planned[filename] != source:
                raise ValueError(f"Conflicting source PDFs for {filename}")
            planned[filename] = source
            records.append(dict(generator=effect["generator"], evaluator=effect["evaluator"],
                                protocol=effect["protocol"], metric=effect["metric"],
                                selection=selection, modifier=modifier,
                                mean_delta=effect[delta_key], pdf=filename,
                                source_pdf=str(source), sha256=digest(source)))
    out.mkdir(parents=True, exist_ok=True)
    for filename, source in planned.items():
        target = out / filename
        shutil.copyfile(source, target)
        assert digest(target) == digest(source)
    with (out / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    notes = ["# Selected maximum-effect graphs", "",
             f"{len(planned)} original PDF plots covering {len(records)} selections across {len(effects)} generator/metric/protocol combinations.", "",
             "Plots are copied directly from the saved evaluation outputs. They are not redrawn or rasterized. Each plot shows the distribution of matched score deltas, not an individual image pair.", "",
             "Largest positive effect: the modifier with the largest positive mean paired delta. Largest absolute change: the modifier with the largest absolute mean paired delta, which can be negative. Selection uses unrounded values within each generator, metric, and protocol. No statistical significance is implied.", "",
             "When both criteria select the same plot, only one PDF is stored; manifest.csv records both selections. Base/full, FG-IAA solo/pairwise, and the three M3 aspects remain separate.", "",
             "Source selection: ../score_summary/effects_for_graphs.csv. Tables: ../score_summary/score_tables.pdf.", "",
             "Filenames: GENERATOR__METRIC__MODIFIER.pdf. The manifest contains original paths, full-precision deltas, and SHA-256 hashes.", "",
             "| Generator | Evaluator | Protocol | Selection | Modifier | Mean Δ | PDF |",
             "|---|---|---|---|---|---:|---|"]
    if compact:
        notes = ["# Compact selection: largest effects", "",
                 "21 original PDF graphs: one modifier per generator and metric, selected by the largest absolute mean paired delta among the six modifiers. A decrease can therefore be selected. No separate positive-effect selection is included.", "",
                 "Protocols: Full for CLIP, HPSv3 and all three M3 aspects; Pairwise for FG-IAA. LAION is image-only and has no Full mode. Each metric has three graphs: SD1.4, SD3.5 and FLUX.2 klein 9B.", "",
                 "Filename format: number__method_and_protocol__generator__modifier__increase_or_decrease_magnitude.pdf. For example, decrease_0.0066 means a negative mean delta of approximately −0.0066. Values in filenames are rounded; the manifest preserves full precision.", "",
                 "Modifier names: detail_quality = Detail and quality; lighting = Lighting; photographic_style = Photographic style; human_anatomy = Human anatomy; filename_cue = Filename cue; photographic_imperfections = Photographic imperfections.", "",
                 "All PDFs are copied without redrawing or rasterization. Deltas are modified minus baseline, matched by generator, scene and seed. Effect sizes are selected within each metric; scales differ across metrics.", "",
                 "| Generator | Evaluator | Protocol | Selection | Modifier | Mean Δ | PDF |",
                 "|---|---|---|---|---|---:|---|"]
    if main_text:
        notes = ["# Five graphs for the thesis main text", "",
                 "One illustrative graph per evaluation method. Within each selected metric/protocol, the generator and modifier with the largest absolute mean paired delta are selected across all three generators and six modifiers. A negative effect can be selected. Delta magnitudes are not compared across different metrics.", "",
                 "CLIP and HPSv3 use Full prompt evaluation; FG-IAA uses Pairwise; LAION uses image-only evaluation. M3 uses Authenticity / Full, chosen for its relevance to perceived photographic realism. M3 quality and correspondence remain in the numerical tables.", "",
                 "These are extreme observed examples, not representative estimates of the typical effect or evidence of statistical significance. Consult ../score_summary/score_tables.pdf for all results.", "",
                 "All PDFs are copied from the original saved vector plots without redrawing. Filenames identify method, protocol, generator, modifier, effect direction and rounded mean delta. The manifest retains full precision and source hashes.", "",
                 "| Generator | Evaluator | Protocol | Selection | Modifier | Mean Δ | PDF |",
                 "|---|---|---|---|---|---:|---|"]
    for record in records:
        notes.append(f"| {record['generator']} | {record['evaluator']} | {record['protocol']} | {record['selection']} | {record['modifier']} | {float(record['mean_delta']):+.4f} | [PDF]({record['pdf']}) |")
    (out / "README.md").write_text("\n".join(notes) + "\n")
    with zipfile.ZipFile(out.parent / f"{folder}.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for filename in [*planned, "README.md", "manifest.csv"]:
            archive.write(out / filename, f"{folder}/{filename}")
    print(f"Copied {len(planned)} original PDFs for {len(records)} selections to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact", action="store_true", help="Only largest absolute effects: Full, FG-IAA Pairwise, and LAION image-only")
    parser.add_argument("--main-text", action="store_true", help="Five graphs: one strongest example per method across generators; M3 Authenticity only")
    args = parser.parse_args()
    main(args.compact, args.main_text)
