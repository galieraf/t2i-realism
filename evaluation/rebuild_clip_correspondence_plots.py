#!/usr/bin/env python3
"""Rebuild CLIP score and paired-delta histograms from saved scores; no inference."""
import argparse
from pathlib import Path

import pandas as pd

from evaluate_clip_correspondence import SCORE_COLUMNS, paired_report_scores, positive_int
from image_scoring_utils import (
    save_distribution_plots, save_delta_distribution_plots, save_paired_scatter_plots,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] /
                        "outputs/image_scores/clip_correspondence")
    parser.add_argument("--bins", type=positive_int, default=30)
    parser.add_argument("--dpi", type=positive_int, default=300)
    parser.add_argument("--scatter-only", action="store_true",
                        help="Export only paired scatter plots from saved scores")
    args = parser.parse_args()
    scored = pd.read_csv(args.output_dir / "per_image_scores.csv", keep_default_na=False)
    paired = paired_report_scores(scored)
    columns = [column for column in SCORE_COLUMNS if column in paired]
    paths, deltas = [], []
    if not args.scatter_only:
        paths = save_distribution_plots(
            paired, columns, args.output_dir, bins=args.bins, dpi=args.dpi, standalone=True)
        deltas = save_delta_distribution_plots(
            paired, columns, args.output_dir, bins=args.bins, dpi=args.dpi)
    scatters = save_paired_scatter_plots(paired, columns, args.output_dir, dpi=args.dpi)
    print(f"Saved {len(paths)} score distributions and {len(deltas)} delta distributions "
          f"and {len(scatters)} scatters in PNG and PDF under {args.output_dir / 'plots'}")


if __name__ == "__main__":
    main()
