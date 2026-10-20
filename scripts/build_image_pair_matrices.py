#!/usr/bin/env python3
"""Build thesis-sized, gapless matrices from existing matched image pairs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import zipfile
from pathlib import Path

from PIL import Image
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
GENERATORS = {
    "SD1.4_prompt_v2": "Stable Diffusion 1.4",
    "SD3.5_prompt_v2": "Stable Diffusion 3.5 Medium",
    "FLUX.2_klein_9B_prompt_v2": "FLUX.2 klein 9B",
}


def select_pairs(rows, category, rng, excluded_scenes=None):
    baseline = {}
    candidates = {}
    for row in rows:
        key = (row["base_prompt_id"], row["seed"])
        if row["modifier_name"] == "none":
            if key in baseline:
                raise ValueError(f"Duplicate baseline: {key}")
            baseline[key] = row
        elif row["modifier_name"] == category:
            if key in candidates:
                raise ValueError(f"Duplicate modified image: {key}")
            candidates[key] = row
    # Four distinct scenes; choose a seed randomly within each scene.
    scenes = {}
    for key in sorted(candidates):
        if key in baseline and key[0] not in (excluded_scenes or set()):
            original, modified = baseline[key], candidates[key]
            if any(original[field] != modified[field] for field in
                   ("base_prompt", "split", "model")):
                raise ValueError(f"Inconsistent matched pair: {key}")
            scenes.setdefault(key[0], []).append((original, modified))
    if len(scenes) < 4:
        raise ValueError(f"Need four distinct matched scenes for {category}")
    return [rng.choice(scenes[scene]) for scene in rng.sample(sorted(scenes), 4)]


def build(args):
    if args.matrices_per_category < 1:
        raise ValueError("--matrices-per-category must be positive")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    components = json.loads((ROOT / "data/prompts/prompt_components_v2.json").read_text())["components"]
    total = len(GENERATORS) * len(components) * args.matrices_per_category
    manifest = {"random_seed": args.seed, "matrices_per_category": args.matrices_per_category,
                "layout": "4 rows x 1 pair; each pair: baseline left, modified right",
                "gaps_px": 0, "width_cm": 12,
                "selection": "four random distinct scenes per matrix, no repeated scenes within each generator/category; random matched seed per scene; no score filtering",
                "matrices": []}
    notes = ["# Matched image-pair matrices", "",
             f"{total} matrices: 3 generators × 6 categories × {args.matrices_per_category} matrices. Each matrix contains four pairs (eight images).", "",
             "Layout: four rows, one pair per row. Baseline on the left; modified image on the right. No gaps, borders, cropping, or retouching. PNG files preserve the original pixels.", "",
             "Each pair matches on generator, base prompt, and generation seed. Scenes are sampled randomly without replacement within each generator/category, including across matrices. A random matched seed is chosen for each scene. Quality scores are not used for selection.", "",
             f"Selection seed: {args.seed}. Rebuilding with the same seed and matrix count reproduces the sample.", "",
             "PDF size: 12 × 24 cm for square source images. PNG resolution: 1024 × 2048 pixels (approximately 217 dpi at that size). Resize on insertion as needed.", "",
             r"LaTeX (graphicx package): \includegraphics[width=\linewidth,height=0.85\textheight,keepaspectratio]{matrix.pdf}", "",
             "image_pair_matrices.pdf contains all matrices, one per page, in the order below. INDEX.csv maps page numbers to generator, category and files. For multiple matrices per category, individual files are grouped in generator/category folders.", "",
             "manifest.json records prompts, generation seeds, source paths and SHA-256 hashes. Numbered matrices use independent samples; the first matrix preserves the earlier four-pair selection for the same random seed.", ""]
    files = []
    with PdfPages(out / "image_pair_matrices.pdf") as combined:
        for generator, generator_label in GENERATORS.items():
            source = args.image_root / generator
            with (source / "metadata.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            for component in components:
                category = component["name"]
                # Independent deterministic stream keeps each matrix reproducible.
                rng = random.Random(f"{args.seed}:{generator}:{category}")
                used_scenes = set()
                for matrix_number in range(1, args.matrices_per_category + 1):
                    pairs = select_pairs(rows, category, rng, used_scenes)
                    used_scenes.update(row[0]["base_prompt_id"] for row in pairs)
                    images, records = [], []
                    for index, (baseline, modified) in enumerate(pairs):
                        paths = [source / row["image_path"] for row in (baseline, modified)]
                        for path in paths:
                            with Image.open(path) as image:
                                images.append(image.convert("RGB"))
                        records.append({"pair": index + 1, "base_prompt_id": baseline["base_prompt_id"],
                                        "seed": baseline["seed"], "base_prompt": baseline["base_prompt"],
                                        "modified_prompt": modified["prompt"], "split": baseline["split"],
                                        "source_paths": [str(p) for p in paths],
                                        "sha256": [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]})
                    sizes = {image.size for image in images}
                    if len(sizes) != 1:
                        raise ValueError(f"Image dimensions differ: {generator}/{category}: {sizes}")
                    width, height = images[0].size
                    matrix = Image.new("RGB", (width * 2, height * 4))
                    for index, image in enumerate(images):
                        matrix.paste(image, ((index % 2) * width, (index // 2) * height))
                    stem = f"{generator}__{category}"
                    folder = out
                    if args.matrices_per_category > 1:
                        folder = out / generator / category
                        folder.mkdir(parents=True, exist_ok=True)
                        stem += f"__{matrix_number:02d}"
                    png = folder / f"{stem}.png"
                    dpi = matrix.width / (12 / 2.54)
                    matrix.save(png, dpi=(dpi, dpi))
                    figure = Figure(figsize=(12 / 2.54, 12 / 2.54 * matrix.height / matrix.width))
                    ax = figure.add_axes((0, 0, 1, 1))
                    ax.imshow(matrix, interpolation="none", aspect="auto")
                    ax.set_axis_off()
                    figure.savefig(folder / f"{stem}.pdf", pad_inches=0)
                    combined.savefig(figure, pad_inches=0)
                    figure.clear()
                    entry = {"generator": generator, "generator_label": generator_label,
                             "category": category, "modifier_text": component["text"],
                             "matrix_number": matrix_number, "page": len(manifest["matrices"]) + 1,
                             "png": str(png.relative_to(out)), "pdf": str((folder / f"{stem}.pdf").relative_to(out)), "size_px": list(matrix.size), "pairs": records}
                    manifest["matrices"].append(entry)
                    notes.extend([f"## {len(manifest['matrices'])}. {generator_label} — {category}", "",
                                  f"Files: [{stem}.png]({png.relative_to(out)}) / [PDF]({(folder / f'{stem}.pdf').relative_to(out)})", "", f"Modifier: {component['text']}", ""])
                    for record in records:
                        notes.append(f"{record['pair']}. {record['base_prompt']} (seed {record['seed']}).")
                    notes.append("")
                    files.extend([png, folder / f"{stem}.pdf"])
                    print(stem, flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    (out / "README.md").write_text("\n".join(notes) + "\n")
    with (out / "INDEX.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["page", "generator", "category", "matrix_number", "png", "pdf"])
        writer.writeheader()
        writer.writerows({key: entry[key] for key in writer.fieldnames} for entry in manifest["matrices"])
    files.extend(out / name for name in ("image_pair_matrices.pdf", "manifest.json", "README.md", "INDEX.csv"))
    with zipfile.ZipFile(out / "image_pair_matrices.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, str(path.relative_to(out)))
    print(f"Saved {len(manifest['matrices'])} matrices to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices-per-category", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261018)
    parser.add_argument("--image-root", type=Path, default=ROOT / "data/generated")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/image_pair_matrices")
    build(parser.parse_args())
