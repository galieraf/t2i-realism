#!/usr/bin/env python3
"""Rebuild standalone HPS v3 plots from existing scores; no inference."""
import argparse
from pathlib import Path

import pandas as pd

from image_scoring_utils import (
    save_distribution_plots, save_delta_distribution_plots, save_paired_scatter_plots,
)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=root / "outputs/image_scores/hps_v3")
    parser.add_argument("--bins", type=int, default=30)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--scatter-only", action="store_true",
                        help="Export only paired scatter plots from saved scores")
    args = parser.parse_args()
    scored = pd.read_csv(args.output_dir / "per_image_scores.csv", keep_default_na=False)
    columns = ["hps_full_prompt", "hps_base_prompt"]
    missing = set(columns) - set(scored.columns)
    if missing:
        raise ValueError(f"HPSv3 requires both prompt modes; missing columns: {sorted(missing)}")
    paths, delta_paths = [], []
    if not args.scatter_only:
        paths = save_distribution_plots(scored, columns, args.output_dir,
                                        bins=args.bins, dpi=args.dpi, standalone=True)
        delta_paths = save_delta_distribution_plots(
            scored, columns, args.output_dir, bins=args.bins, dpi=args.dpi)
        paths.extend(delta_paths)
    scatters = save_paired_scatter_plots(scored, columns, args.output_dir, dpi=args.dpi)
    paths.extend(scatters)
    print(f"Saved {len(paths)} standalone figures, each in PNG and PDF:")
    print(args.output_dir / "plots")
    print(f"Includes {len(scatters)} paired scatters and {len(delta_paths)} paired delta distributions; prompt modes have separate folders.")


if __name__ == "__main__":
    main()
