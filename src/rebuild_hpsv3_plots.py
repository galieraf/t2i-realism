#!/usr/bin/env python3
"""Rebuild standalone HPS v3 plots from existing scores; no inference."""
import argparse
from pathlib import Path

import pandas as pd

from image_scoring_utils import save_distribution_plots


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=root / "outputs/image_scores/hps_v3")
    parser.add_argument("--bins", type=int, default=30)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    scored = pd.read_csv(args.output_dir / "per_image_scores.csv", keep_default_na=False)
    columns = [c for c in ["hps_full_prompt", "hps_base_prompt"] if c in scored.columns]
    paths = save_distribution_plots(scored, columns, args.output_dir,
                                    bins=args.bins, dpi=args.dpi, standalone=True)
    print(f"Saved {len(paths)} standalone figures, each in PNG and PDF:")
    print(args.output_dir / "plots")


if __name__ == "__main__":
    main()
