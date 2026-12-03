#!/usr/bin/env python3
"""Plot saved paired CLIP distances, one scatter per generator/category; no inference."""
from __future__ import annotations

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd

from clip_distance_utils import linear_statistics
from laion_face_experiment import ROOT, project_path

DEFAULT_OUTPUT = ROOT / "outputs/laion_face_keep1k_v1/512/clip_distances"
X = "distance_generated_real_image"
Y = "distance_generated_caption"
LEGACY_Y = "distance_generated_original_caption"
GROUP = ["generator", "model", "modifier_name"]


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip(".") or "unnamed"


def validate_distances(data):
    if Y not in data and LEGACY_Y in data:
        data[Y] = data[LEGACY_Y]
    if "caption_source" not in data:
        data["caption_source"] = "laion"
    if len(data.caption_source.unique()) != 1 or not data.caption_source.isin(["laion", "blip"]).all():
        raise ValueError("Use one explicit caption source (laion or blip) per distance table.")
    required = {*GROUP, "base_prompt_id", "sample_id", X, Y}
    if missing := required - set(data):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if data.empty or data[list(required)].isna().any().any():
        raise ValueError("Distance table must contain nonempty, complete paired rows.")
    for column in X, Y:
        data[column] = pd.to_numeric(data[column], errors="raise")
        if not np.isfinite(data[column]).all() or not data[column].between(0, 2).all():
            raise ValueError(f"Invalid cosine distances in {column}; expected finite values in [0, 2].")
    if data.duplicated([*GROUP, "base_prompt_id"]).any():
        raise ValueError("Duplicate reference ID in a generator/category group.")
    mapping = data[["base_prompt_id", "sample_id"]].drop_duplicates()
    if mapping.base_prompt_id.duplicated().any() or mapping.sample_id.duplicated().any():
        raise ValueError("Inconsistent mapping between base_prompt_id and sample_id.")
    expected = set(data.base_prompt_id)
    for key, group in data.groupby(GROUP, sort=True):
        if len(group) < 2 or set(group.base_prompt_id) != expected:
            raise ValueError(f"Incomplete paired reference coverage in {key}.")
    # Each selected generator must contain the same set of experimental categories.
    categories = set(data.modifier_name)
    for key, group in data.groupby(["generator", "model"]):
        if set(group.modifier_name) != categories:
            raise ValueError(f"Incomplete category coverage in {key}.")


def build_plots(input_csv, output_dir, dpi=300):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    data = pd.read_csv(input_csv, keep_default_na=False, dtype={"sample_id": str})
    validate_distances(data)
    caption_source = data.caption_source.iloc[0]
    caption_label = "BLIP caption of real photo" if caption_source == "blip" else "original LAION caption"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Common axis limits allow comparisons across the standalone plots.
    values = data[[X, Y]].to_numpy()
    low, high = float(values.min()), float(values.max())
    padding = max((high - low) * 0.06, 0.02)
    low, high = max(0, low - padding), min(2, high + padding)
    summary, index = [], []
    with plt.rc_context({"font.size": 10}), PdfPages(output_dir / "all_scatter_plots.pdf") as book:
        for (generator, model, category), group in data.groupby(GROUP, sort=True):
            x, y = group[X].to_numpy(), group[Y].to_numpy()
            stats = linear_statistics(x, y)
            blocked = group.get("safety_status", pd.Series("", index=group.index)).isin(
                ["blocked", "legacy_black"]).to_numpy()
            truncated = group.get("caption_truncated", pd.Series(False, index=group.index)).astype(
                str).str.lower().isin(["true", "1"]).to_numpy()
            summary.append(dict(zip(GROUP, (generator, model, category))) | stats |
                           {"caption_source": caption_source, "n_caption_truncated": int(truncated.sum()),
                            "n_blocked_or_suspected": int(blocked.sum())})
            fig, ax = plt.subplots(figsize=(7.2, 6.5), layout="constrained")
            ax.scatter(x[~blocked], y[~blocked], s=13, alpha=0.5, linewidths=0, label="Matched samples")
            if blocked.any():
                ax.scatter(x[blocked], y[blocked], s=24, alpha=0.8, marker="x", color="tab:orange",
                           label="Blocked / legacy black (included)")
            ax.plot([low, high], [low, high], color="0.6", ls=":", lw=1, label="y = x (reference)")
            if stats["slope"] is not None:
                line_x = np.asarray([x.min(), x.max()])
                ax.plot(line_x, stats["slope"] * line_x + stats["intercept"], color="tab:red", lw=1.6,
                        label="OLS fit with intercept")

            def number(name):
                value = stats[name]
                return "undefined" if value is None else f"{value:.3f}"

            annotation = (f"n = {stats['n']}\nPearson r = {number('pearson_r')}\n"
                          f"Spearman ρ = {number('spearman_rho')}\nR² = {number('r_squared')}")
            if stats["slope"] is not None:
                annotation += f"\ny = {stats['slope']:.3f}x {stats['intercept']:+.3f}"
            annotation += f"\nTruncated captions: {int(truncated.sum())}"
            ax.text(0.03, 0.97, annotation, transform=ax.transAxes, va="top", fontsize=9,
                    bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "0.85"})
            ax.set(xlabel="Cosine distance: generated image ↔ real LAION photo",
                   ylabel=f"Cosine distance: generated image ↔ {caption_label}",
                   title=f"{generator} / {category}\nCLIP ViT-B/32 · matched reference pairs",
                   xlim=(low, high), ylim=(low, high))
            ax.set_aspect("equal", adjustable="box")
            ax.grid(alpha=0.15)
            ax.legend(loc="lower right", fontsize=8)
            folder = output_dir / safe_name(generator) / safe_name(model)
            folder.mkdir(parents=True, exist_ok=True)
            stem = folder / f"{safe_name(category)}_scatter"
            for extension in ("png", "pdf"):
                fig.savefig(stem.with_suffix(f".{extension}"), dpi=dpi)
            book.savefig(fig)
            plt.close(fig)
            index.append({"generator": generator, "model": model, "modifier_name": category,
                          "png": str(stem.with_suffix(".png").relative_to(output_dir)),
                          "pdf": str(stem.with_suffix(".pdf").relative_to(output_dir))})
    pd.DataFrame(summary).to_csv(output_dir / "summary.csv", index=False)
    pd.DataFrame(index).to_csv(output_dir / "plot_index.csv", index=False)
    print(f"Saved {len(summary)} scatter plots (PNG + PDF), combined PDF and summary: {output_dir}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_OUTPUT / "per_image_distances.csv")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT / "plots")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    if args.dpi < 1:
        parser.error("--dpi must be positive")
    build_plots(project_path(args.input_csv), project_path(args.output_dir), args.dpi)


if __name__ == "__main__":
    main()
