#!/usr/bin/env python3
"""Arrange original evaluation PDFs into a bookmarked atlas; no new plots."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import textwrap
import zipfile
from collections import Counter
from pathlib import Path

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from PIL import Image
from pypdf import PdfReader, PdfWriter, Transformation
from pypdf.annotations import Link

from build_supervisor_report import ROOT, GENERATORS, collect_plots, label, read_csv

EVALUATORS = ["CLIP correspondence", "FG-IAA", "LAION aesthetics", "HPSv3", "M3 quality", "M3 correspondence", "M3 authenticity"]
COMPONENTS = ["none", "detail_quality", "lighting", "photographic_style", "human_anatomy", "filename_cue", "photographic_imperfections"]
INK, ACCENT, MUTED = "#172635", "#176b70", "#546675"
PORTRAIT = (8.27, 11.69)
LANDSCAPE = (16.54, 11.69)
METHODS = [
    ("CLIP correspondence", "https://github.com/openai/CLIP",
     "CLIP ViT-B/32 encodes an image and a text description into a shared embedding space. Their cosine similarity measures semantic correspondence: higher values mean stronger image-text alignment. Both base and full prompt scores are calculated. This score measures correspondence rather than photographic realism."),
    ("FG-IAA / FGAesQ", "https://github.com/yzc-ippl/FG-IAA",
     "FGAesQ uses CLIP ViT-B/16 features and differential image tokens to predict an aesthetic rating on a 1–10 scale. Solo scores each image independently, using one reproducible random patch sample. Pairwise evaluates a modified/baseline pair with similarity-guided patches that emphasize differences between the images; each score depends on its comparison partner. Both protocols are image-only. Deltas are calculated separately for solo and pairwise scores."),
    ("LAION Aesthetic Predictor V1", "https://github.com/LAION-AI/aesthetic-predictor",
     "A learned linear head maps normalized CLIP ViT-L/14 image embeddings to a predicted aesthetic score. Higher values indicate greater predicted aesthetic appeal. The evaluator receives only the image, so it has one image-only protocol. Its figures show individual score distributions, baseline overlays, and paired score changes."),
    ("HPSv3", "https://github.com/MizzenAI/HPSv3",
     "This Qwen2-VL-based vision-language reward model is trained to predict human preferences from image comparisons conditioned on text. The reported score is its raw reward mean, mu. Higher scores indicate stronger predicted preference. Every image is scored with both its base scene description and its full generation prompt."),
    ("M3-AGIQA", "https://github.com/strawhatboy/M3-AGIQA",
     "An adapted MiniCPM vision-language model performs multi-round image analysis, and an xLSTM predictor estimates human ratings. Separate checkpoints assess quality, correspondence with the prompt, and authenticity (perceived realism). Each aspect is scored with both base and full prompts; scores are clipped to [0, 5]. The three aspects remain separate because they measure different properties."),
]


def canvas(title, subtitle, page_number, report_date, size=LANDSCAPE):
    figure = Figure(figsize=size, facecolor="white")
    figure.text(.035, .968, title, fontsize=19, color=INK, weight="bold", va="top")
    figure.text(.035, .927, subtitle, fontsize=10, color=MUTED, va="top")
    if size == LANDSCAPE:
        figure.text(.965, .927, "Contents", fontsize=10, color=ACCENT, ha="right", va="top")
    figure.text(.035, .021, "Prompt modifier evaluation · " + report_date, fontsize=8, color=MUTED)
    figure.text(.965, .021, str(page_number), fontsize=8, color=MUTED, ha="right")
    return figure


def text(figure, value, y, width=87, fontsize=11, gap=.035):
    lines = textwrap.wrap(value, width=width)
    figure.text(.065, y, "\n".join(lines), va="top", fontsize=fontsize, color=INK, linespacing=1.5)
    return y - len(lines) * fontsize * 1.5 / (figure.get_figheight() * 72) - gap


def pdf_page(figure):
    buffer = io.BytesIO()
    with PdfPages(buffer) as pdf:
        pdf.savefig(figure)
    return PdfReader(buffer).pages[0]


def plan_pages(plots, first_figure_page):
    pages, sections = [], []
    for evaluator in EVALUATORS:
        for generator in GENERATORS:
            sections.append(dict(evaluator=evaluator, generator=generator, page=first_figure_page+len(pages)))
            for component in COMPONENTS:
                selected = [p for p in plots if p["evaluator"] == evaluator and p["generator"] == generator and p["category"] == component]
                if selected:
                    pages.append(dict(evaluator=evaluator, generator=generator, component=component, plots=selected))
    if sum(len(p["plots"]) for p in pages) != len(plots):
        raise ValueError("Some original figures were not assigned to a page")
    return pages, sections


def build_atlas(out, plots, report_date):
    contents_blocks = [EVALUATORS[:4], EVALUATORS[4:]]
    first_figure_page = 2 + len(contents_blocks)
    planned, sections = plan_pages(plots, first_figure_page)
    writer = PdfWriter()
    figure = canvas("How to read the graphs", "CLIP · FG-IAA · LAION · HPSv3 · M3-AGIQA", 1, report_date, PORTRAIT)
    paragraphs = [
        ("Score distributions", "A histogram shows the distribution of all individual image scores for one generator, component, evaluator, and scoring protocol. Scores from all scenes, seeds, and dataset splits are pooled. The horizontal axis is the score; the vertical axis is the percentage of images in each bin."),
        ("Baseline overlays", "Two score distributions are placed on the same axes: images generated from the base prompt alone (no modifier), and images generated with one added modifier. This compares the overall distributions; it is not a histogram of pairwise differences."),
        ("Paired comparisons and deltas", "For each base prompt, keep the generator and random seed fixed. Generate one baseline image with the base prompt, then another image with the same base prompt plus one modifier. Compare these two images using delta = modified score minus baseline score. Repeat across all base prompts and seeds. A delta histogram shows the distribution of these matched score differences, with one observation per pair."),
        ("Interpreting a delta", "Positive delta means the modifier image received a higher score; negative delta means a lower score. Mean and median delta describe the average and central change. Positive delta (%) is the fraction of pairs with an increase. Histogram heights are percentages of pairs per bin. A higher score refers to the property measured by that evaluator."),
        ("Base versus full prompt scoring", "For CLIP, HPSv3, and M3-AGIQA, base scoring supplies the common base scene description to the evaluator for both images. Full scoring supplies each image's own generation prompt: base text for the baseline, and base text plus one modifier for the modified image. Thus full-mode deltas include a change in the evaluator's text as well as in the image. Full does not mean all modifiers combined."),
        ("Image-only scoring and navigation", "LAION and FG-IAA do not receive prompt text. FG-IAA solo and pairwise are explained on page 2. Use the clickable contents on pages 3–4 or the bookmarks sidebar to find an evaluator, generator, or component. Base/full and solo/pairwise appear in separate columns. Compare axis tick labels when comparing plots."),
    ]
    y = .842
    for heading, paragraph in paragraphs:
        figure.text(.065, y, heading, fontsize=12, color=ACCENT, weight="bold")
        y = text(figure, paragraph, y-.028, width=96, fontsize=10)
    figure.savefig(out / "atlas_reading_guide_preview.png", dpi=110)
    writer.add_page(pdf_page(figure))
    figure = canvas("Evaluation methods", "What each score measures and how it is calculated", 2, report_date, PORTRAIT)
    y = .845
    for name, url, description in METHODS:
        figure.text(.065, y, name, fontsize=12, color=ACCENT, weight="bold")
        y = text(figure, description, y-.028, width=98, fontsize=9.5, gap=.025)
        figure.text(.065, y+.007, url, fontsize=8, color=ACCENT, url=url)
        y -= .021
    figure.savefig(out / "atlas_methods_preview.png", dpi=110)
    writer.add_page(pdf_page(figure))
    toc_links = []
    for toc_index, block in enumerate(contents_blocks, start=2):
        figure = canvas("Contents", f"Part {toc_index-1} of 2 · click a generator row", toc_index+1, report_date, PORTRAIT)
        y = .835
        for evaluator in block:
            figure.text(.065, y, evaluator, fontsize=13, color=ACCENT, weight="bold")
            y -= .04
            for section in [s for s in sections if s["evaluator"] == evaluator]:
                figure.text(.085, y, GENERATORS[section["generator"]], fontsize=10, color=INK)
                figure.text(.92, y, str(section["page"]+1), fontsize=10, color=INK, ha="right")
                toc_links.append((toc_index, section["page"], (.075*PORTRAIT[0]*72,(y-.012)*PORTRAIT[1]*72,.93*PORTRAIT[0]*72,(y+.014)*PORTRAIT[1]*72)))
                y -= .035
            y -= .04
        writer.add_page(pdf_page(figure))
    metrics, generator_nodes, entries = {}, {}, []
    for index, spec in enumerate(planned, start=first_figure_page):
        evaluator, generator = spec["evaluator"], spec["generator"]
        protocols = ["Image only"] if evaluator == "LAION aesthetics" else ["Solo", "Pairwise"] if evaluator == "FG-IAA" else ["Base prompt", "Full prompt"]
        kinds = ["Score overlay", "Paired change"] if evaluator == "FG-IAA" else ["Score distribution", "Score overlay", "Paired change"]
        if spec["component"] == "none":
            kinds = ["Score distribution"]
        figure = canvas(evaluator + " · " + GENERATORS[generator], label(spec["component"]), index+1, report_date)
        for col, protocol in enumerate(protocols):
            figure.text(.5 if len(protocols)==1 else .27+col*.47, .882, protocol, color=ACCENT, fontsize=13, weight="bold", ha="center")
        image_only_grid = len(protocols)==1 and len(kinds)>1
        grid = {"Score distribution":(0,0), "Score overlay":(1,0), "Paired change":(.5,1)}
        row_count = 2 if image_only_grid else len(kinds)
        row_height = (.785-.03*(row_count-1))/row_count
        for position, kind in enumerate(kinds):
            col, row = grid[kind] if image_only_grid else (None, position)
            top = .845-row*(row_height+.03)
            if image_only_grid:
                figure.text(.27+col*.47, top+.009, kind, fontsize=9, color=MUTED, ha="center")
            else:
                figure.text(.035, top+.009, kind, fontsize=9, color=MUTED)
        page = pdf_page(figure)
        placements = []
        for plot in spec["plots"]:
            col, row = protocols.index(plot["protocol"]), kinds.index(plot["kind"])
            if image_only_grid:
                col, row = grid[plot["kind"]]
            left = (.15 if len(protocols)==1 and not image_only_grid else .045+col*.47)*LANDSCAPE[0]*72
            bottom = (.845-(row+1)*row_height-row*.03)*LANDSCAPE[1]*72
            cell_width, cell_height = (.70 if len(protocols)==1 and not image_only_grid else .43)*LANDSCAPE[0]*72, row_height*LANDSCAPE[1]*72
            original_path = plot["path"].with_suffix(".pdf")
            original = PdfReader(original_path).pages[0]
            width, height = float(original.mediabox.width), float(original.mediabox.height)
            scale = min(cell_width/width, cell_height/height)
            x = left + (cell_width-width*scale)/2
            y = bottom + (cell_height-height*scale)/2
            transform = Transformation().translate(-float(original.mediabox.left), -float(original.mediabox.bottom)).scale(scale).translate(x,y)
            page.merge_transformed_page(original, transform, expand=False)
            placements.append((plot["path"], x/72, y/72, width*scale/72, height*scale/72))
            entries.append(dict(page=index+1, source=str(original_path.relative_to(ROOT)),
                                sha256=hashlib.sha256(original_path.read_bytes()).hexdigest(),
                                evaluator=evaluator, generator=generator, category=spec["component"],
                                protocol=plot["protocol"], kind=plot["kind"]))
        writer.add_page(page)
        if evaluator not in metrics:
            metrics[evaluator] = writer.add_outline_item(evaluator, index, bold=True)
        key = (evaluator, generator)
        if key not in generator_nodes:
            generator_nodes[key] = writer.add_outline_item(GENERATORS[generator], index, parent=metrics[evaluator])
        writer.add_outline_item(label(spec["component"]), index, parent=generator_nodes[key])
        writer.add_annotation(index, Link(rect=(.78*LANDSCAPE[0]*72,.913*LANDSCAPE[1]*72,.965*LANDSCAPE[0]*72,.945*LANDSCAPE[1]*72), target_page_index=2))
        # Use original PNGs only for local layout previews, never for the atlas.
        if index in [5, 25, 44, 65]:
            for path, x, y, width, height in placements:
                ax = figure.add_axes([x/LANDSCAPE[0], y/LANDSCAPE[1], width/LANDSCAPE[0], height/LANDSCAPE[1]])
                with Image.open(path) as image:
                    ax.imshow(image)
                ax.axis("off")
            figure.savefig(out / f"atlas_preview_page_{index+1}.png", dpi=110)
        if (index-first_figure_page+1) % 20 == 0:
            print(f"Assembled {index-first_figure_page+1}/{len(planned)} figure pages", flush=True)
    for toc_index, target, rect in toc_links:
        writer.add_annotation(toc_index, Link(rect=rect, target_page_index=target))
    writer.add_outline_item("How to read the graphs", 0)
    writer.add_outline_item("Evaluation methods", 1)
    writer.add_outline_item("Contents", 2)
    writer.add_metadata({"/Title":"CLIP, FG-IAA, LAION, HPSv3 and M3-AGIQA — figure atlas", "/Subject":"Score distributions and paired prompt-modifier comparisons"})
    writer.page_mode = "/UseOutlines"
    writer.compress_identical_objects(remove_duplicates=True, remove_unreferenced=True)
    with (out / "evaluation_graphs.pdf").open("wb") as stream:
        writer.write(stream)
    manifest = dict(date=report_date, figures=len(plots), pages=len(writer.pages),
                    figure_counts=dict(Counter(e["evaluator"] for e in entries)), sections=sections, entries=entries)
    (out / "evaluation_graphs_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def build_classifier_table(out, classifier_root, report_date):
    rows = read_csv(classifier_root / "classifier_results_summary.csv")
    with PdfPages(out / "classifier_results.pdf") as pdf:
        for page, (generator, name) in enumerate(GENERATORS.items(), start=1):
            figure = canvas("Classifier test results", name, page, report_date, PORTRAIT)
            text(figure, "Binary F1 measures component presence; multi-label F1 is macro F1. Balanced accuracy, AUROC, and EER for the multi-label model are macro averages. "
                 "Higher F1, balanced accuracy, and AUROC are better; lower EER is better.", .845, fontsize=10)
            selected = [r for r in rows if r["generator"] == generator]
            data = [[label(r["task"]).removeprefix("Binary "), *[f'{float(r[k]):.3f}' for k in ("test_f1","test_balanced_accuracy","test_auroc","test_eer")]] for r in selected]
            ax = figure.add_axes([.06,.37,.88,.31]); ax.axis("off")
            table = ax.table(cellText=data, colLabels=["Task","F1","Balanced acc.","AUROC","EER"],
                             colWidths=[.42,.13,.19,.13,.13], cellLoc="left", loc="upper center")
            table.auto_set_font_size(False); table.set_fontsize(10); table.scale(1,2.4)
            for (r,c), cell in table.get_celld().items():
                cell.set_edgecolor("#dbe4e7")
                if r==0:
                    cell.set_facecolor("#edf2f3"); cell.set_text_props(weight="bold")
            text(figure, "These results measure whether prompt components leave detectable visual effects. They do not measure improved image quality or realism.", .34, fontsize=10)
            text(figure, "Source: classifier snapshot 20260913_191522, classifier_results_summary.csv. Values are copied from the saved results.", .23, fontsize=9)
            pdf.savefig(figure)
            if page==1: figure.savefig(out / "classifier_preview.png", dpi=110)
    shutil.copyfile(classifier_root / "classifier_results_summary.csv", out / "classifier_results.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"reports/supervisor_review")
    parser.add_argument("--date", default="2026-10-11")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    classifier_root = ROOT / "outputs/20260913_191522"
    plots = [p for p in collect_plots(ROOT/"outputs/image_scores", classifier_root) if p["evaluator"] in EVALUATORS]
    if Counter(p["evaluator"] for p in plots) != Counter({"CLIP correspondence":114,"FG-IAA":72,"LAION aesthetics":57,"HPSv3":114,"M3 quality":114,"M3 correspondence":114,"M3 authenticity":114}):
        raise ValueError("Incomplete distribution/delta coverage for the current dataset")
    for plot in plots:
        if not plot["path"].with_suffix(".pdf").is_file():
            raise FileNotFoundError(plot["path"].with_suffix(".pdf"))
    manifest = build_atlas(args.output_dir, plots, args.date)
    build_classifier_table(args.output_dir, classifier_root, args.date)
    with zipfile.ZipFile(args.output_dir / "evaluation_review_package.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ("evaluation_graphs.pdf","classifier_results.pdf","classifier_results.csv"):
            archive.write(args.output_dir / name, name)
    print(f"Built {manifest['pages']}-page atlas with {manifest['figures']} original PDF figures")
    for name in ("evaluation_graphs.pdf","classifier_results.pdf","evaluation_review_package.zip"):
        print(f"{name}: {(args.output_dir/name).stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
