"""Matched solo and pair-conditioned FG-IAA histograms, built from saved scores."""
import math
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

from image_scoring_utils import paired_score_deltas, paired_scatter_limits, render_paired_scatter


def prepare_plot_data(solo=None, pairwise=None):
    """Normalize both protocols to one row per modifier and matching baseline."""
    frames = []
    if solo is not None:
        frame = paired_score_deltas(solo, ["fg_iaa_score"])
        frame["mode"] = "solo"
        frames.append(frame)
    if pairwise is not None:
        frame = pairwise.copy()
        keys = ["generator", "model", "base_prompt_id", "seed", "modifier_name"]
        if "split" in frame:
            keys.append("split")
        if frame.empty or frame.duplicated(keys).any() or frame.modifier_name.eq("none").any():
            raise ValueError("Pairwise plots require nonempty unique modifier/baseline pairs")
        frame["mode"] = "pairwise"
        frames.append(frame)
    if not frames:
        raise ValueError("Supply solo and/or pairwise scores")
    columns = ["generator", "model", "modifier_name", "mode", "modified_score", "baseline_score"]
    data = pd.concat([frame[columns] for frame in frames], ignore_index=True)
    if data.empty:
        raise ValueError("No modifier/baseline pairs to plot")
    for column in ["modified_score", "baseline_score"]:
        data[column] = pd.to_numeric(data[column], errors="raise")
        if not data[column].map(math.isfinite).all():
            raise ValueError(f"Nonfinite {column}")
    # Recompute rather than trusting a potentially stale CSV delta column.
    data["delta"] = data.modified_score - data.baseline_score
    if not data.delta.map(math.isfinite).all():
        raise ValueError("Nonfinite delta")
    return data


def histogram_specs(data, bins=30):
    """Compute figures without rendering. Axes are shared across supplied modes."""
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
        raise ValueError("bins must be a positive integer")
    specs = []
    for (generator, model), group in data.groupby(["generator", "model"], sort=True):
        values = group[["modified_score", "baseline_score"]].to_numpy().ravel()
        low, high = float(values.min()), float(values.max())
        margin = (high - low) * .05 if high > low else .5
        score_edges = np.linspace(low - margin, high + margin, bins + 1)
        extent = float(group.delta.abs().max())
        extent = extent * 1.05 if extent else .5
        delta_edges = np.linspace(-extent, extent, bins + 1)
        local = []
        for (mode, modifier), pairs in group.groupby(["mode", "modifier_name"], sort=True):
            def percentages(column, edges):
                return np.histogram(pairs[column].to_numpy(), bins=edges)[0] * (100. / len(pairs))
            local.append(dict(
                generator=generator, model=model, mode=mode, modifier=modifier,
                score_edges=score_edges, delta_edges=delta_edges,
                pairs=pairs, scatter_limits=paired_scatter_limits(group),
                modified_percent=percentages("modified_score", score_edges),
                baseline_percent=percentages("baseline_score", score_edges),
                delta_percent=percentages("delta", delta_edges),
                mean_delta=float(pairs.delta.mean()), median_delta=float(pairs.delta.median()),
                positive_delta=float(pairs.delta.gt(0).mean()),
            ))
        score_ymax = max(max(s["modified_percent"].max(), s["baseline_percent"].max())
                         for s in local) * 1.15
        delta_ymax = max(s["delta_percent"].max() for s in local) * 1.15
        for spec in local:
            spec.update(score_ymax=score_ymax, delta_ymax=delta_ymax)
        specs.extend(local)
    return specs


def render_plot(spec, kind, path, dpi):
    """Render one PNG and PDF; called only by an explicit plotting request."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    model_title = {
        "black-forest-labs/FLUX.2-klein-9B": "FLUX.2 klein 9B",
        "CompVis/stable-diffusion-v1-4": "Stable Diffusion 1.4",
        "stabilityai/stable-diffusion-3.5-medium": "Stable Diffusion 3.5 Medium",
    }.get(spec["model"], str(spec["model"]).rsplit("/", 1)[-1])
    category = str(spec["modifier"]).replace("_", " ").capitalize()
    mode = "Solo" if spec["mode"] == "solo" else "Pairwise"
    if kind == "scatter":
        render_paired_scatter(
            spec["pairs"], spec["scatter_limits"], path,
            f"{model_title} — {category} vs no modifier ({mode})",
            "FG-IAA aesthetic score", dpi=dpi)
        return
    fig = Figure(figsize=(7, 4.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.set_title(f"{model_title} — {category} vs no modifier ({mode})")
    if kind == "vs_baseline":
        edges = spec["score_edges"]
        for values, color in [(spec["baseline_percent"], "#2874A6"),
                              (spec["modified_percent"], "#D47721")]:
            ax.stairs(values, edges, fill=True, alpha=.22, color=color)
        # Draw opaque outlines after both fills so overlaps do not obscure them.
        for values, color, label in [
                (spec["baseline_percent"], "#2874A6", "Matching baseline"),
                (spec["modified_percent"], "#D47721", "Modifier")]:
            ax.stairs(values, edges, linewidth=1.6, color=color, label=label)
        ax.set_xlabel("FG-IAA aesthetic score")
        ax.set_ylim(0, spec["score_ymax"])
    else:
        edges = spec["delta_edges"]
        ax.stairs(spec["delta_percent"], edges, fill=True, alpha=.55, color="#2874A6")
        ax.axvline(0, color="#333333", linewidth=1.2, label="No change")
        ax.axvline(spec["mean_delta"], color="#D47721", linestyle="--", label="Mean Δ")
        ax.set_xlabel("Δ FG-IAA aesthetic score (modifier − baseline)")
        ax.set_ylim(0, spec["delta_ymax"])
        ax.text(.98, .97,
                f"Mean Δ: {spec['mean_delta']:+.3f}\nMedian Δ: {spec['median_delta']:+.3f}\n"
                f"Positive Δ: {spec['positive_delta']:.1%}",
                transform=ax.transAxes, ha="right", va="top", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", alpha=.85))
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylabel("Pairs per bin (%)")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(path, dpi=dpi)
        fig.savefig(path.with_suffix(".pdf"))
    finally:
        fig.clear()


def save_fg_iaa_plots(output_dir, solo=None, pairwise=None, bins=30, dpi=300,
                      scatter_only=False):
    """Save scatters, distributions and delta histograms in plots/{solo,pairwise}/... ."""
    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi < 1:
        raise ValueError("dpi must be a positive integer")
    specs = histogram_specs(prepare_plot_data(solo, pairwise), bins=bins)
    paths = []
    for spec in specs:
        folder = Path(output_dir) / "plots" / spec["mode"]
        for label in ["generator", "model"]:
            folder /= f"{label}={quote(str(spec[label]), safe='')}"
        for kind in (["scatter"] if scatter_only else ["vs_baseline", "deltas", "scatter"]):
            path = folder / kind / f"{quote(str(spec['modifier']), safe='')}.png"
            render_plot(spec, kind, path, dpi)
            paths.append(path)
    return paths


def load_saved_scores(output_dir, mode="both", pair_output_dir=None):
    """Read all requested CSVs before rendering; no model or source images needed."""
    if mode not in {"both", "solo", "pairwise"}:
        raise ValueError("Unknown plot mode")
    output_dir = Path(output_dir)
    pair_output_dir = Path(pair_output_dir) if pair_output_dir else output_dir / "pairwise"
    solo = (pd.read_csv(output_dir / "per_image_scores.csv", keep_default_na=False)
            if mode in {"both", "solo"} else None)
    pairwise = (pd.read_csv(pair_output_dir / "per_pair_scores.csv", keep_default_na=False)
                if mode in {"both", "pairwise"} else None)
    return solo, pairwise
