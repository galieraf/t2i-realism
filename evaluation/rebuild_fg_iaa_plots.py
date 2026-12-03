#!/usr/bin/env python3
"""Build FG-IAA solo/pairwise score and delta plots from CSVs, without inference."""
import argparse
from pathlib import Path

from fg_iaa_plots import load_saved_scores, save_fg_iaa_plots


def main(argv=None):
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=root / "outputs/image_scores/fg_iaa")
    parser.add_argument("--pair-output-dir", type=Path)
    parser.add_argument("--mode", choices=["both", "solo", "pairwise"], default="both")
    parser.add_argument("--bins", type=int, default=30)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--scatter-only", action="store_true",
                        help="Export only paired scatter plots from saved scores")
    args = parser.parse_args(argv)
    solo, pairwise = load_saved_scores(args.output_dir, args.mode, args.pair_output_dir)
    paths = save_fg_iaa_plots(args.output_dir, solo, pairwise, bins=args.bins, dpi=args.dpi,
                              scatter_only=args.scatter_only)
    print(f"Saved {len(paths)} figures, each in PNG and PDF, under {args.output_dir / 'plots'}")


if __name__ == "__main__":
    main()
