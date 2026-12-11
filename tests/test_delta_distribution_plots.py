"""Pairing, normalization and summary consistency without inference."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from image_scoring_utils import paired_score_deltas, save_delta_distribution_plots, save_reports


class DeltaDistributionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        rows = []
        for generator, offset in [("a", 0), ("b", 1000)]:
            for seed, delta in enumerate([-2, 0, 4]):
                for modifier in ["none", "lighting", "detail_quality"]:
                    if modifier == "detail_quality" and seed == 2:
                        continue
                    change = delta if modifier == "lighting" else (-1 if modifier != "none" else 0)
                    score = offset + seed * 10 + change
                    rows.append(dict(generator=generator, model=generator + "/model",
                                     image_path=f"{seed}_{modifier}.png", base_prompt_id=0,
                                     seed=seed, modifier_name=modifier,
                                     aesthetic_score=score, other=score * 2))
        self.data = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)

    def test_individual_pairs_match_seeds_and_generators_and_summary(self):
        paired = paired_score_deltas(self.data, ["aesthetic_score", "other"])
        self.assertEqual(len(paired), 20)
        self.assertFalse(paired.modifier_name.eq("none").any())
        for _, group in paired.groupby(["generator", "metric", "modifier_name"]):
            multiplier = 2 if group.metric.iloc[0] == "other" else 1
            expected = [-2, 0, 4] if group.modifier_name.iloc[0] == "lighting" else [-1, -1]
            self.assertEqual(group.sort_values("seed").delta.tolist(),
                             [d * multiplier for d in expected])
            self.assertTrue(group.baseline_image_path.str.endswith("_none.png").all())
        _, summary = save_reports(self.data, ["aesthetic_score", "other"],
                                  ["aesthetic_score", "other"], self.root)
        for row in summary.itertuples():
            group = paired.loc[paired.generator.eq(row.generator) &
                               paired.metric.eq(row.metric) &
                               paired.modifier_name.eq(row.modifier_name)]
            self.assertEqual(row.pair_count, len(group))
            self.assertAlmostEqual(row.mean_delta, group.delta.mean())
            self.assertAlmostEqual(row.median_delta, group.delta.median())
            self.assertAlmostEqual(row.win_rate, group.delta.gt(0).mean())

    def test_histogram_normalization_shared_axes_zero_mean_and_stats(self):
        snapshots = {}
        original = Figure.savefig

        def capture(fig, path, **kwargs):
            if Path(path).suffix == ".png":
                ax = fig.axes[0]
                snapshots[Path(path)] = dict(histogram=ax.patches[0].get_data(),
                                            xlim=ax.get_xlim(), ylim=ax.get_ylim(),
                                            lines=[line.get_xdata() for line in ax.lines],
                                            text=ax.texts[0].get_text())
                self.assertEqual(ax.get_ylabel(), "Pairs per bin (%)")
                self.assertEqual(ax.get_xlabel(), "Δ LAION aesthetic score (modifier − base prompt)")
                self.assertTrue(ax.get_title().endswith(" vs base prompt"))
                self.assertNotIn("higher is better", ax.get_xlabel())
                self.assertEqual(ax.get_legend_handles_labels()[1], ["No change", "Mean Δ"])
                self.assertNotIn("Pairs:", ax.texts[0].get_text())
                self.assertNotIn("Zero Δ", ax.texts[0].get_text())
            original(fig, path, **kwargs)

        with patch.object(Figure, "savefig", capture):
            paths = save_delta_distribution_plots(self.data, ["aesthetic_score"],
                                                  self.root, bins=6, dpi=40)
        self.assertEqual(len(paths), 4)
        for path in paths:
            self.assertEqual(path.parent.name, "deltas")
            self.assertTrue(path.read_bytes().startswith(b"\x89PNG"))
            self.assertTrue(path.with_suffix(".pdf").read_bytes().startswith(b"%PDF"))
            panel = snapshots[path]
            self.assertAlmostEqual(panel["histogram"].values.sum(), 100)
            self.assertEqual(panel["xlim"][0], -panel["xlim"][1])
            self.assertEqual(list(panel["lines"][0]), [0, 0])
            if path.stem == "lighting":
                self.assertAlmostEqual(panel["lines"][1][0], 2 / 3)
                self.assertIn("Mean Δ: +0.667", panel["text"])
                self.assertIn("Median Δ: +0.000", panel["text"])
                self.assertIn("Positive Δ: 33.3%", panel["text"])
                sibling = snapshots[path.with_name("detail_quality.png")]
                np.testing.assert_array_equal(panel["histogram"].edges, sibling["histogram"].edges)
                self.assertEqual(panel["ylim"], sibling["ylim"])
        self.assertFalse(list(self.root.rglob("*.csv")))

    def test_invalid_pairs_fail_before_plot_export(self):
        invalid = [self.data[self.data.modifier_name.ne("none")],
                   pd.concat([self.data, self.data.iloc[:1]]),
                   self.data.assign(aesthetic_score=float("nan")),
                   self.data.assign(aesthetic_score=float("inf"))]
        for data in invalid:
            with self.subTest(), self.assertRaises(ValueError):
                save_delta_distribution_plots(data, ["aesthetic_score"], self.root)
        mismatched = self.data.copy()
        mismatched.loc[mismatched.modifier_name.ne("none"), "seed"] += 100
        with self.assertRaisesRegex(ValueError, "Missing baseline"):
            paired_score_deltas(mismatched, ["aesthetic_score"])
        for bins in (0, -1, 1.5, True):
            with self.subTest(bins=bins), self.assertRaises(ValueError):
                save_delta_distribution_plots(self.data, ["aesthetic_score"], self.root, bins=bins)
        self.assertFalse(list(self.root.rglob("*.png")))

    def test_baseline_only_and_zero_deltas(self):
        paths = save_delta_distribution_plots(self.data[self.data.modifier_name.eq("none")],
                                              ["aesthetic_score"], self.root)
        self.assertEqual(paths, [])
        data = self.data.copy()
        data["aesthetic_score"] = 1
        with patch.object(Figure, "savefig"):
            paths = save_delta_distribution_plots(data, ["aesthetic_score"], self.root)
        self.assertEqual(len(paths), 4)


if __name__ == "__main__":
    unittest.main()
