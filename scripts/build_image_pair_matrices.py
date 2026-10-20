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


def select_pairs(rows, category, rng):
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
        if key in baseline:
            original, modified = baseline[key], candidates[key]
            if any(original[field] != modified[field] for field in
                   ("base_prompt", "split", "model")):
                raise ValueError(f"Inconsistent matched pair: {key}")
            scenes.setdefault(key[0], []).append((original, modified))
    if len(scenes) < 4:
        raise ValueError(f"Need four distinct matched scenes for {category}")
    return [rng.choice(scenes[scene]) for scene in rng.sample(sorted(scenes), 4)]


def build(args):
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    components = json.loads((ROOT / "data/prompts/prompt_components_v2.json").read_text())["components"]
    manifest = {"random_seed": args.seed, "layout": "4 rows x 1 pair; each pair: baseline left, modified right",
                "gaps_px": 0, "width_cm": 12, "selection": "four uniformly sampled distinct scenes, random matched seed per scene; no score filtering",
                "matrices": []}
    notes = ["# Матрицы пар для диплома", "",
             "18 матриц: 3 генератора × 6 категорий. В каждой 4 пары (8 изображений).",
             "Раскладка: 4 ряда по 1 паре. В каждом ряду: без модификатора | с модификатором.",
             "Зазоров и рамок нет. Изображения не обрезаются и не ретушируются; PNG сохраняет исходные пиксели.",
             "Внутри каждой пары совпадают генератор, базовый промпт и seed. Для каждой матрицы случайно выбираются четыре разные сцены и по одному seed для каждой; оценки качества не используются.",
             f"Seed выборки: {args.seed}. Повторный запуск с тем же seed воспроизводит выборку.",
             "PNG и отдельные PDF содержат только изображения. При ширине 12 см высота — 24 см (примерно 217 dpi). Размер при вставке можно изменить.",
             r"LaTeX (нужен пакет graphicx): \includegraphics[width=\linewidth,height=0.85\textheight,keepaspectratio]{SD1.4_prompt_v2__lighting.pdf}",
             "Все матрицы также собраны в image_pair_matrices.pdf: одна матрица на страницу, без подписей. Порядок страниц соответствует списку ниже.",
             "Названия файлов, промпты, seeds и SHA-256 исходников записаны в manifest.json.", ""]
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
                pairs = select_pairs(rows, category, rng)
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
                png = out / f"{stem}.png"
                dpi = matrix.width / (12 / 2.54)
                matrix.save(png, dpi=(dpi, dpi))
                figure = Figure(figsize=(12 / 2.54, 12 / 2.54 * matrix.height / matrix.width))
                ax = figure.add_axes((0, 0, 1, 1))
                ax.imshow(matrix, interpolation="none", aspect="auto")
                ax.set_axis_off()
                figure.savefig(out / f"{stem}.pdf", pad_inches=0)
                combined.savefig(figure, pad_inches=0)
                figure.clear()
                entry = {"generator": generator, "generator_label": generator_label,
                         "category": category, "modifier_text": component["text"],
                         "png": png.name, "pdf": f"{stem}.pdf", "size_px": list(matrix.size), "pairs": records}
                manifest["matrices"].append(entry)
                notes.extend([f"## {len(manifest['matrices'])}. {generator_label} — {category}", "",
                              f"Файл: `{stem}.png` / `.pdf`", "", f"Модификатор: {component['text']}", ""])
                for record in records:
                    notes.append(f"{record['pair']}. {record['base_prompt']} (seed {record['seed']}).")
                notes.append("")
                files.extend([png, out / f"{stem}.pdf"])
                print(stem, flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    (out / "README.md").write_text("\n".join(notes) + "\n")
    files.extend(out / name for name in ("image_pair_matrices.pdf", "manifest.json", "README.md"))
    with zipfile.ZipFile(out / "image_pair_matrices.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.name)
    print(f"Saved {len(manifest['matrices'])} matrices to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261018)
    parser.add_argument("--image-root", type=Path, default=ROOT / "data/generated")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/image_pair_matrices")
    build(parser.parse_args())
