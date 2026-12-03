#!/usr/bin/env python3
"""Rebuild M3-AGIQA plots from saved scores, separated by full/base prompt mode."""
import argparse
from pathlib import Path

import pandas as pd

from image_scoring_utils import (
    save_distribution_plots, save_delta_distribution_plots, save_paired_scatter_plots, paired_score_deltas,
)
from m3_agiqa_utils import ASPECTS, metric_columns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "outputs/image_scores/m3_agiqa_jobs",
                        help="One results directory or a parent containing multiple runs")
    parser.add_argument("--bins", type=int, default=30)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--prompt-modes", nargs="+", choices=["full_prompt", "base_prompt"],
                        default=["full_prompt", "base_prompt"],
                        help="Required modes across results files for each model/aspect (default: both)")
    parser.add_argument("--scatter-only", action="store_true",
                        help="Export only paired scatter plots from saved scores")
    args = parser.parse_args()
    direct = args.output_dir / "per_image_scores.csv"
    files = [direct] if direct.is_file() else sorted(args.output_dir.rglob("per_image_scores.csv"))
    if not files:
        raise FileNotFoundError(f"No per_image_scores.csv under {args.output_dir}")
    # A mode may live in its own CSV. Check coverage across all discovered runs
    # before exporting any figures, rather than requiring both modes in every CSV.
    allowed = metric_columns(ASPECTS, ["full_prompt", "base_prompt"])
    selected = metric_columns(ASPECTS, args.prompt_modes)
    coverage = {}
    runs = []
    for path in files:
        scored = pd.read_csv(path, keep_default_na=False)
        if not any(column in scored for column in allowed):
            raise ValueError(f"No M3-AGIQA score columns in {path}")
        columns = [column for column in selected if column in scored]
        if not columns:
            continue  # Explicit mode selection excludes runs from the other mode.
        paired_score_deltas(scored, columns)  # Validate all scores/pairs before plotting.
        for (generator, model), _ in scored.groupby(["generator", "model"]):
            for aspect in ASPECTS:
                modes = {mode for mode in args.prompt_modes
                         if f"m3_{aspect}_{mode}" in columns}
                if modes:
                    coverage.setdefault((generator, model, aspect), set()).update(modes)
        runs.append((path, scored, columns))
    if not runs:
        raise ValueError("No results for the requested M3 prompt modes")
    missing = {f"{generator} | {model} | {aspect}": sorted(set(args.prompt_modes) - modes)
               for (generator, model, aspect), modes in coverage.items()
               if set(args.prompt_modes) - modes}
    if missing:
        raise ValueError(f"Missing requested M3 prompt modes across results files: {missing}")
    total = 0
    for path, scored, columns in runs:
        paths, delta_paths = [], []
        if not args.scatter_only:
            paths = save_distribution_plots(scored, columns, path.parent, bins=args.bins,
                                            dpi=args.dpi, standalone=True)
            delta_paths = save_delta_distribution_plots(
                scored, columns, path.parent, bins=args.bins, dpi=args.dpi)
            paths.extend(delta_paths)
        scatters = save_paired_scatter_plots(scored, columns, path.parent, dpi=args.dpi)
        paths.extend(scatters)
        total += len(paths)
        print(f"Saved {len(paths)} figures in PNG and PDF under {path.parent / 'plots'}")
    print(f"Total: {total} figures; prompt modes separated into full_prompt/ and base_prompt/.")


if __name__ == "__main__":
    main()
