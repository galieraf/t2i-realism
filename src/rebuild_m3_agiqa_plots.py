#!/usr/bin/env python3
"""Rebuild M3-AGIQA plots from saved scores, separated by full/base prompt mode."""
import argparse
from pathlib import Path

import pandas as pd

from image_scoring_utils import save_distribution_plots
from m3_agiqa_utils import ASPECTS, metric_columns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "outputs/image_scores/m3_agiqa_jobs",
                        help="One results directory or a parent containing multiple runs")
    parser.add_argument("--bins", type=int, default=30)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    direct = args.output_dir / "per_image_scores.csv"
    files = [direct] if direct.is_file() else sorted(args.output_dir.rglob("per_image_scores.csv"))
    if not files:
        raise FileNotFoundError(f"No per_image_scores.csv under {args.output_dir}")
    allowed = set(metric_columns(ASPECTS, ["full_prompt", "base_prompt"]))
    total = 0
    for path in files:
        scored = pd.read_csv(path, keep_default_na=False)
        columns = [column for column in scored if column in allowed]
        if not columns:
            raise ValueError(f"No M3-AGIQA score columns in {path}")
        paths = save_distribution_plots(scored, columns, path.parent, bins=args.bins,
                                        dpi=args.dpi, standalone=True)
        total += len(paths)
        print(f"Saved {len(paths)} figures in PNG and PDF under {path.parent / 'plots'}")
    print(f"Total: {total} figures; prompt modes separated into full_prompt/ and base_prompt/.")


if __name__ == "__main__":
    main()
