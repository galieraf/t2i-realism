#!/usr/bin/env python3
"""Export one matched real / LAION / BLIP triplet per portrait A4 page."""
from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
import random

from PIL import Image

from blip_caption_data import reference_identity
from compare_laion_face_caption_experiments import generation_settings
from laion_face_experiment import (
    DEFAULT_EXPERIMENT, MODELS, ROOT, load_experiment, read_csv,
    reference_image, sha256_file, validate_generated_rows,
)

LABELS = {
    "none": "No modifier",
    "detail_quality": "Detail and quality",
    "lighting": "Lighting",
    "photographic_style": "Photographic style",
    "human_anatomy": "Human anatomy",
    "filename_cue": "Filename cue",
    "photographic_imperfections": "Photographic imperfections",
}
GENERATOR_LABELS = {
    "SD1.4": "Stable Diffusion 1.4",
    "SD3.5": "Stable Diffusion 3.5 Medium",
    "FLUX.2_klein_9B": "FLUX.2 klein 9B",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-reference", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--blip-reference", type=Path, default=ROOT / "data/laion_face_keep1k_blip_base_v1")
    parser.add_argument("--original-generated", type=Path, default=ROOT / "data/generated/laion_face_keep1k_v1/512")
    parser.add_argument("--blip-generated", type=Path, default=ROOT / "data/generated/laion_face_keep1k_blip_base_v1/512")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/laion_face_triplets_a4")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261025)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="Update existing report PDFs and metadata")
    return parser.parse_args(argv)


def load_run(directory, experiment, selection, prompts, generator):
    config = json.loads((directory / "run_config.json").read_text())
    if (config["generator"] != generator
            or config["selection_sha256"] != sha256_file(experiment / "selection.json")
            or config["prompts_sha256"] != selection["artifact_sha256"]["prompts/prompts_v2.json"]):
        raise ValueError(f"Generation belongs to a different experiment: {directory}")
    rows = read_csv(directory / "metadata.csv")
    validate_generated_rows(rows, prompts, config["model"], int(config["seed_offset"]))
    indexed = {(int(row["base_prompt_id"]), row["modifier_name"]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate image identities: {directory}")
    flags_path = directory / "safety_flags.csv"
    flags = {row["image_path"]: row.get("status", "unrecorded")
             for row in read_csv(flags_path)} if flags_path.exists() else {}
    return {"directory": directory, "config": config, "rows": indexed, "flags": flags}


def plan(args):
    if args.count < 1:
        raise ValueError("--count must be positive")
    original, blip = args.original_reference, args.blip_reference
    selection, references, prompts = load_experiment(original, verify_images=False)
    blip_selection, blip_references, blip_prompts = load_experiment(blip, verify_images=False)
    if (reference_identity(references) != reference_identity(blip_references)
            or blip_selection["caption_provenance"]["parent_selection_sha256"]
            != sha256_file(original / "selection.json")):
        raise ValueError("The experiments do not use the same original photographs")
    components = json.loads((original / "prompts/components.json").read_text())["components"]
    categories = ["none"] + [component["name"] for component in components]
    modifiers = {"none": "", **{c["name"]: c["text"] for c in components}}
    real = {int(row["base_prompt_id"]): row for row in references}
    captions = {int(row["base_prompt_id"]): row["caption"] for row in blip_references}
    runs = {}
    for generator in MODELS:
        pair = [load_run(root / generator, experiment, selected, planned, generator)
                for root, experiment, selected, planned in (
                    (args.original_generated, original, selection, prompts),
                    (args.blip_generated, blip, blip_selection, blip_prompts))]
        if generation_settings(pair[0]["config"]) != generation_settings(pair[1]["config"]):
            raise ValueError(f"Generation settings differ between caption sources: {generator}")
        runs[generator] = pair
    selected_ids, used = {}, set()
    for category in categories:
        candidates = [identity for identity in sorted(real)
                      if identity not in used and all((identity, category) in run["rows"]
                      for pair in runs.values() for run in pair)]
        if len(candidates) < args.count:
            raise ValueError(f"Insufficient distinct matched photographs for {category}")
        selected_ids[category] = random.Random(f"{args.seed}:{category}").sample(candidates, args.count)
        used.update(selected_ids[category])
    records = []
    for generator, pair in runs.items():
        for category in categories:
            for number, identity in enumerate(selected_ids[category], 1):
                a, b = [run["rows"][(identity, category)] for run in pair]
                if (a["seed"] != b["seed"] or a["modifier_text"] != b["modifier_text"]
                        or a["prompt_id"] != b["prompt_id"]):
                    raise ValueError(f"Mismatched image pair: {generator}/{category}/{identity}")
                reference = real[identity]
                paths = [reference_image(Path(selection["source_dataset"]), reference)]
                for run, row in zip(pair, (a, b)):
                    path = (run["directory"] / row["image_path"]).resolve(strict=True)
                    if not path.is_relative_to(run["directory"].resolve()):
                        raise ValueError(f"Image path escapes generation directory: {path}")
                    paths.append(path)
                records.append({
                    "generator": generator, "category": category, "number": number,
                    "base_prompt_id": identity, "sample_id": reference["sample_id"],
                    "generation_seed": int(a["seed"]), "modifier_text": modifiers[category],
                    "original_caption": reference["caption"], "blip_caption": captions[identity],
                    "original_prompt": a["prompt"], "blip_prompt": b["prompt"],
                    "source_paths": [str(path) for path in paths],
                    "real_sha256": reference["sha256"],
                    "safety_status": [run["flags"].get(row["image_path"], "unrecorded")
                                      for run, row in zip(pair, (a, b))],
                })
    protected = [original, blip, Path(selection["source_dataset"]),
                 args.original_generated, args.blip_generated]
    output = args.output_dir.resolve()
    if any(output == path.resolve() or output.is_relative_to(path.resolve()) for path in protected):
        raise ValueError("Output directory overlaps source data")
    return records, categories, runs


def load_panels(record, size):
    panels, hashes, dimensions = [], [], []
    for index, name in enumerate(record["source_paths"]):
        data = Path(name).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if index == 0 and digest != record["real_sha256"]:
            raise ValueError(f"Original photograph has changed: {name}")
        with Image.open(io.BytesIO(data)) as image:
            dimensions.append(list(image.size))
            if index and image.size != (size, size):
                raise ValueError(f"Generated dimensions differ from expected: {name}")
            panel = image.convert("RGB")
            if index == 0:
                panel.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            panels.append(panel)
        hashes.append(digest)
    record.update(source_sha256=hashes, source_dimensions=dimensions)
    return panels


@lru_cache(maxsize=1024)
def description_layout(text, width_pt, height_pt):
    """Wrap complete descriptions to measured font widths, without truncation."""
    from matplotlib.backends.backend_agg import RendererAgg
    from matplotlib.font_manager import FontProperties

    renderer = RendererAgg(1, 1, 72)
    for font_size in (9, 8.5, 8, 7.5, 7):
        font = FontProperties(family="DejaVu Sans", size=font_size)

        def fits(value):
            return renderer.get_text_width_height_descent(value, font, ismath=False)[0] <= width_pt

        lines, current = [], ""
        for word in text.split():
            combined = current + " " + word if current else word
            if fits(combined):
                current = combined
                continue
            if current:
                lines.append(current)
                current = ""
            # Keep long URLs or other unbroken strings inside the text column.
            for character in word:
                if current and not fits(current + character):
                    lines.append(current)
                    current = ""
                current += character
        if current:
            lines.append(current)
        body_height = max(1, len(lines)) * font_size * 1.2
        heading_height = 8.5 * 1.2
        total_height = heading_height + 4 + body_height
        if total_height <= height_pt:
            return "\n".join(lines), font_size, total_height, heading_height
    raise ValueError("Description does not fit the A4 text column without truncation")


def triplet_figure(record, panels):
    """A4 portrait: three 85 mm image slots and full descriptions on the right."""
    from matplotlib.figure import Figure

    width, height, side, top, gap = 210, 297, 85, 25, 4
    left = (width - side) / 2
    figure = Figure(figsize=(width / 25.4, height / 25.4), facecolor="white")
    figure.text(0.5, 1 - 11 / height,
                f"{GENERATOR_LABELS[record['generator']]}  |  {LABELS[record['category']]}",
                fontsize=11, weight="bold", ha="center", va="center")
    figure.text(0.5, 1 - 18 / height,
                f"Example {record['number']:02d}  |  Reference ID {record['base_prompt_id']}"
                f"  |  Seed {record['generation_seed']}",
                fontsize=8, color="0.35", ha="center", va="center")
    descriptions = (
        ("LAION description", record["original_caption"]),
        ("LAION prompt", record["original_prompt"]),
        ("BLIP prompt", record["blip_prompt"]),
    )
    text_left, text_right = left + side + 7, width - 9
    for row, (panel, label, (heading, description)) in enumerate(zip(
            panels, ("Original", "LAION caption", "BLIP caption"), descriptions)):
        slot_top = top + row * (side + gap)
        # Fit the complete photograph inside its square slot without stretching.
        ratio = min(side / panel.width, side / panel.height)
        fitted_width, fitted_height = panel.width * ratio, panel.height * ratio
        x = left + (side - fitted_width) / 2
        y = height - slot_top - (side + fitted_height) / 2
        axes = figure.add_axes((x / width, y / height, fitted_width / width, fitted_height / height))
        axes.imshow(panel, interpolation="none", aspect="auto")
        axes.set_axis_off()
        figure.text((left - 6) / width, 1 - (slot_top + side / 2) / height,
                    label, fontsize=9, ha="right", va="center")
        wrapped, font_size, total_height, heading_height = description_layout(
            description, (text_right - text_left) * 72 / 25.4, (side - 4) * 72 / 25.4)
        text_top = height - slot_top - side / 2 + total_height * 25.4 / 72 / 2
        figure.text(text_left / width, text_top / height, heading, fontsize=8.5,
                    family="DejaVu Sans", weight="bold", ha="left", va="top",
                    parse_math=False, gid=f"description-heading-{row}")
        figure.text(text_left / width, (text_top - (heading_height + 4) * 25.4 / 72) / height,
                    wrapped, fontsize=font_size, family="DejaVu Sans", linespacing=1.2,
                    ha="left", va="top", parse_math=False, gid=f"description-body-{row}")
    return figure


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build(args):
    records, categories, runs = plan(args)
    print(f"Validated {len(records)} triplets: {len(MODELS)} generators × "
          f"{len(categories)} categories × {args.count} photographs", flush=True)
    if args.dry_run:
        return
    out = args.output_dir
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        raise ValueError(f"Output is not empty; select a new --output-dir: {out}")
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/t2i-triplets-matplotlib")
    from matplotlib.backends.backend_pdf import PdfPages

    documents = []
    for generator in MODELS:
        size = int(runs[generator][0]["config"]["width"])
        if int(runs[generator][0]["config"]["height"]) != size:
            raise ValueError("This layout requires square generated images")
        folder = out / generator
        folder.mkdir(parents=True, exist_ok=True)
        for category in categories:
            group = [r for r in records if r["generator"] == generator and r["category"] == category]
            pdf = folder / f"{category}.pdf"
            temporary = pdf.with_suffix(".tmp.pdf")
            with PdfPages(temporary, metadata={
                "Title": f"{GENERATOR_LABELS[generator]} - {LABELS[category]}",
                "Subject": "A4 portrait; one real / LAION caption / BLIP caption triplet per page",
            }) as document:
                for page, record in enumerate(group, 1):
                    panels = load_panels(record, size)
                    figure = triplet_figure(record, panels)
                    document.savefig(figure, pad_inches=0, bbox_inches=None)
                    figure.clear()
                    record.update(pdf=str(pdf.relative_to(out)), page=page)
            temporary.replace(pdf)
            documents.append({"generator": generator, "category": category,
                              "pages": len(group), "pdf": str(pdf.relative_to(out))})
            print(f"Saved {generator}/{category}: {len(group)} A4 pages", flush=True)
    manifest = {
        "schema_version": 3, "random_seed": args.seed, "count_per_condition": args.count,
        "page_size_mm": [210, 297], "image_slot_mm": [85, 85], "triplets_per_page": 1,
        "label_language": "English",
        "descriptions_right_of_images": ["original_caption", "original_prompt", "blip_prompt"],
        "layout_top_to_bottom": ["real photograph", "generated from LAION caption", "generated from BLIP caption"],
        "selection": "Random without replacement; same IDs across generators within each category; "
                     "different photographs across categories; no quality or score filtering.",
        "rendering": "One vertical triplet per portrait A4 page, in three 85 mm square slots. "
                     "Full photographs fitted with preserved aspect ratio; originals downsampled only "
                     "if their longer side exceeds 1024 px; generated pixels retained; "
                     "lossless raster images embedded in PDFs; English vector labels outside images; "
                     "complete descriptions and generation prompts printed to the right without truncation.",
        "inputs": {str(path): sha256_file(path) for path in (
            args.original_reference / "selection.json", args.blip_reference / "selection.json",
            *(run["directory"] / filename for pair in runs.values() for run in pair
              for filename in ("run_config.json", "metadata.csv")))},
        "documents": documents, "triplets": records,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    write_csv(out / "INDEX.csv", documents, ["generator", "category", "pages", "pdf"])
    write_csv(out / "captions.csv", records,
              ["generator", "category", "page", "base_prompt_id", "sample_id", "generation_seed",
               "original_caption", "blip_caption", "modifier_text", "original_prompt", "blip_prompt", "pdf"])
    notes = [
        "# LAION-Face triplets on A4", "",
        f"{len(documents)} PDFs with {args.count} pages each; {len(records)} triplets in total.", "",
        "Every page is portrait A4 (210 × 297 mm), with exactly one column of three images. "
        "Top to bottom: Original, LAION caption, BLIP caption. "
        "Image slots are 85 × 85 mm; all labels are in English and placed outside the images.", "",
        "Full descriptions appear to the right of each image. The original photograph shows its "
        "LAION description; the two generated images show the actual LAION and BLIP generation "
        "prompts, including the category modifier. Text wraps without truncation.", "",
        "Photographs retain their full frame and aspect ratio. Originals are downsampled only "
        "when their longer side exceeds 1024 px. Generated images retain their native pixels. "
        "Print at actual size (100%) for the intended dimensions.", "",
        "One PDF per generator and category, with one matched triplet per page. "
        "The same modifier is appended to both captions; `none` is the extra baseline without a modifier.", "",
        f"Random selection seed: {args.seed}. No quality or metric filtering. "
        "Each category uses the same photographs across all generators, with different photographs "
        "across categories. Each triplet matches on photograph ID, modifier, and generation seed.", "",
        "`captions.csv` contains the descriptions and full generation prompts, indexed by PDF and page. "
        "`manifest.json` records source paths, hashes, dimensions, and selection details. "
        "`INDEX.csv` lists all PDF documents.", "",
        "## Documents", "", "| Generator | Category | Pages | PDF |",
        "|---|---|---|---|",
    ]
    notes.extend(f"| {GENERATOR_LABELS[d['generator']]} | {LABELS[d['category']]} | "
                 f"{d['pages']} | [PDF]({d['pdf']}) |" for d in documents)
    notes.extend(["", "## Rebuild", "", "```bash",
                  ".venv/bin/python scripts/laion_face/build_laion_face_triplets.py --output-dir reports/laion_face_triplets_a4_new",
                  "```", ""])
    (out / "README.md").write_text("\n".join(notes), encoding="utf-8")
    print(f"Saved {len(documents)} PDFs with {len(records)} A4 pages to {out}", flush=True)


if __name__ == "__main__":
    build(parse_args())
