#!/usr/bin/env python3
"""Collect six FLUX evaluation examples and their existing matched matrices."""
import csv
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENERATOR = "FLUX.2_klein_9B_prompt_v2"
# Two positive and two negative image-score examples, followed by two
# prompt-correspondence examples. Selection is within FLUX and each metric.
SELECTIONS = [
    ("01_Image_FG-IAA_Pairwise_Positive", "Image scores", "fg_pairwise", "positive", "Detail and quality"),
    ("02_Image_HPSv3_Full_Positive", "Image scores", "hps_full_prompt", "positive", "Human anatomy"),
    ("03_Image_LAION_Negative", "Image scores", "aesthetic_score", "absolute", "Photographic imperfections"),
    ("04_Image_M3_Authenticity_Full_Negative", "Image scores", "m3_authenticity_full_prompt", "absolute", "Photographic imperfections"),
    ("05_Prompt_CLIP_Full_Positive", "Prompt correspondence", "clip_sim_full", "absolute", "Photographic imperfections"),
    ("06_Prompt_M3_Correspondence_Full_Negative", "Prompt correspondence", "m3_correspondence_full_prompt", "absolute", "Photographic imperfections"),
]


def copy_checked(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    checksum = hashlib.sha256(source.read_bytes()).hexdigest()
    assert hashlib.sha256(target.read_bytes()).hexdigest() == checksum
    return checksum


def main():
    out = ROOT / "reports/flux_thesis_examples"
    with (ROOT / "reports/score_summary/effects_for_graphs.csv").open(encoding="utf-8-sig", newline="") as stream:
        effects = {r["metric"]: r for r in csv.DictReader(stream) if r["generator"] == GENERATOR}
    with (ROOT / "reports/score_summary/score_tables.csv").open(encoding="utf-8-sig", newline="") as stream:
        scores = [r for r in csv.DictReader(stream) if r["generator"] == GENERATOR and r["modifier_name"] != "none"]
    records, modifiers = [], []
    notes = ["# FLUX.2 klein 9B: six thesis examples", "",
             "All six graphs use FLUX.2 klein 9B. Four image-score examples show two increases and two decreases; two further graphs show prompt correspondence. HPSv3 and M3 Authenticity are text-conditioned even though they are grouped with image scores here.", "",
             "FG-IAA uses Pairwise. CLIP, HPSv3 and M3 use Full prompt evaluation. LAION is image-only. Delta = modified score minus matched baseline score; each graph contains 5000 pairs (1000 scenes × 5 seeds), pooled across splits.", "",
             "The FG-IAA and HPSv3 examples use the largest positive mean delta within FLUX for that metric. The remaining examples use the largest absolute mean delta within FLUX for that metric. Values are not compared across different evaluators or M3 aspects. These are selected extreme examples, without statistical significance testing.", "",
             "Full prompt evaluation supplies each image's actual generation prompt to the evaluator. Prompt-correspondence changes therefore reflect changes to both the image and the evaluation text.", "",
             "## Graphs", "",
             "| File | Role | Evaluation | Modifier | Mean Δ |",
             "|---|---|---|---|---:|"]
    for stem, role, metric, criterion, label in SELECTIONS:
        effect = effects[metric]
        key = "largest_positive" if criterion == "positive" else "largest_absolute"
        modifier, delta = effect[f"{key}_modifier"], float(effect[f"{key}_delta"])
        local = [r for r in scores if r["metric"] == metric]
        if criterion == "positive":
            assert delta == max(float(r["mean_delta"]) for r in local) and delta > 0
        else:
            assert abs(delta) == max(abs(float(r["mean_delta"])) for r in local)
        assert (delta > 0) == stem.endswith("Positive")
        source = Path(effect[f"{criterion}_plot"]).with_suffix(".pdf")
        target = out / "graphs" / f"{stem}__{modifier}.pdf"
        checksum = copy_checked(source, target)
        records.append(dict(file=str(target.relative_to(out)), role=role, metric=metric,
                            evaluator=effect["evaluator"], protocol=effect["protocol"],
                            modifier=modifier, modifier_label=label, mean_delta=delta,
                            selection=key, source=str(source), sha256=checksum))
        notes.append(f"| [{stem}]({target.relative_to(out)}) | {role} | {effect['evaluator']} / {effect['protocol']} | {label} | {delta:+.4f} |")
        if modifier not in modifiers:
            modifiers.append(modifier)
    notes.extend(["", "## Image matrices", "",
                  "Start with photographic_imperfections: it is the modifier used in graphs 03–06. The other two matrices accompany the positive examples (01–02). Each matrix contains four randomly selected matched pairs from FLUX: baseline left, modified right, one pair per row, without gaps. Matrix examples were sampled independently of scores; they are not the largest-delta image pairs.", "",
                  "Each matrix is 1024 × 2048 pixels, with a default PDF size of 12 × 24 cm. LaTeX can resize it while preserving its aspect ratio.", ""])
    matrix_root = ROOT / "reports/image_pair_matrices"
    matrix_manifest = json.loads((matrix_root / "manifest.json").read_text())
    selected_matrices = []
    for modifier in modifiers:
        entry = next(m for m in matrix_manifest["matrices"] if m["generator"] == GENERATOR and m["category"] == modifier)
        for extension in ("pdf", "png"):
            source = matrix_root / entry[extension]
            target = out / "matrices" / f"FLUX__{modifier}.{extension}"
            copy_checked(source, target)
            notes.append(f"- [{modifier} ({extension.upper()})]({target.relative_to(out)})")
        selected_matrices.append(entry)
    (out / "matrix_sources.json").write_text(json.dumps(selected_matrices, ensure_ascii=False, indent=2) + "\n")
    with (out / "graph_manifest.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (out / "README.md").write_text("\n".join(notes) + "\n")
    with zipfile.ZipFile(out.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.rglob("*")):
            if path.is_file():
                archive.write(path, str(Path(out.name) / path.relative_to(out)))
    print(f"Saved {len(records)} graphs and {len(modifiers)} image matrices to {out}")


if __name__ == "__main__":
    main()
