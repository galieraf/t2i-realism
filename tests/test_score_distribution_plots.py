"""Validate plot grouping, normalization and complete category samples without inference."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from image_scoring_utils import save_distribution_plots


class DistributionPlotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        rows = []
        for generator, offset in [("a", 0), ("b", 100)]:
            for seed in range(3):
                for modifier in ["none", "lighting"]:
                    if modifier == "lighting" and seed == 2:
                        continue  # Overlay must still include all three baseline images.
                    score = offset + 10 * seed + (modifier != "none")
                    rows.append(dict(generator=generator, model=generator + "/model",
                                     image_path=f"{seed}_{modifier}.png", base_prompt_id=0,
                                     # Deliberately unrelated seeds: histograms must not pair images.
                                     seed=seed if modifier == "none" else seed + 100,
                                     modifier_name=modifier,
                                     quality=score, authenticity=1000 + score * 2))
        self.data = pd.DataFrame(rows)

    def test_plots_keep_metrics_and_generators_separate_and_use_all_baselines(self):
        snapshots = {}
        original_savefig = Figure.savefig

        def capture(fig, path, **kwargs):
            panels = []
            for ax in fig.axes:
                if ax.get_visible():
                    histograms = [patch.get_data() for patch in ax.patches]
                    panels.append(dict(title=ax.get_title(), histograms=histograms,
                                       xlim=ax.get_xlim(), ylim=ax.get_ylim()))
            snapshots[path] = panels
            original_savefig(fig, path, **kwargs)

        with patch.object(Figure, "savefig", capture):
            paths = save_distribution_plots(self.data, ["quality", "authenticity"],
                                            self.root, bins=4, dpi=40)
        self.assertEqual(len(paths), 8)  # Two grids for each generator/metric.
        self.assertEqual(len(set(paths)), 8)
        self.assertFalse(list(self.root.rglob("*.csv")))
        for path in paths:
            self.assertTrue(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            panels = snapshots[path]
            for panel in panels:
                for histogram in panel["histograms"]:
                    self.assertAlmostEqual(histogram.values.sum(), 100.0)
                    self.assertEqual(len(histogram.edges), 5)
            if path.name == "vs_baseline.png":
                self.assertEqual(len(panels), 1)
                self.assertEqual("lighting vs base prompt\nBase prompt: n = 3 | category: n = 2",
                                 panels[0]["title"])
                baseline = panels[0]["histograms"][0]
                # The third baseline (seed=2) belongs in every baseline histogram.
                self.assertEqual(np.count_nonzero(baseline.values), 3)
                self.assertAlmostEqual(baseline.values[-1], 100 / 3)
                singles = snapshots[path.with_name("by_category.png")]
                self.assertEqual(len(singles), 2)
                self.assertIn("n = 3", singles[0]["title"])
                self.assertGreater(singles[0]["histograms"][0].values[-1], 0)
                np.testing.assert_array_equal(singles[0]["histograms"][0].values, baseline.values)
                np.testing.assert_array_equal(singles[1]["histograms"][0].values,
                                              panels[0]["histograms"][2].values)
                for single in singles:
                    np.testing.assert_array_equal(single["histograms"][0].edges, baseline.edges)
                    self.assertEqual(single["xlim"], panels[0]["xlim"])
                    self.assertEqual(single["ylim"], panels[0]["ylim"])
        self.assertFalse((self.root / "model").exists())  # Slashes in labels stay in one segment.

    def test_single_constant_baseline_is_plottable(self):
        data = self.data.iloc[:1].copy()
        data["quality"] = 0.0
        paths = save_distribution_plots(data, ["quality"], self.root, bins=4, dpi=40)
        self.assertEqual([path.name for path in paths], ["by_category.png"])
        self.assertGreater(paths[0].stat().st_size, 100)

    def test_standalone_plots_keep_histograms_and_remove_technical_labels(self):
        snapshots = {}

        def capture(fig, path, **kwargs):
            if Path(path).suffix == ".png":
                self.assertEqual(len(fig.axes), 1)
                ax = fig.axes[0]
                self.assertNotIn("higher is better", ax.get_xlabel())
                self.assertNotIn("n =", ax.get_title())
                snapshots[Path(path)] = dict(
                    title=ax.get_title(), histograms=[p.get_data() for p in ax.patches],
                    xlim=ax.get_xlim(), ylim=ax.get_ylim())

        data = self.data[self.data.generator.eq("a")].copy()
        data["generator"] = "SD1.4_prompt_v2"
        data["model"] = "CompVis/stable-diffusion-v1-4"
        with patch.object(Figure, "savefig", capture):
            paths = save_distribution_plots(data, ["quality"], self.root,
                                            bins=4, standalone=True)
        self.assertEqual(len(paths), 3)
        baseline_path = next(p for p in paths if p.name == "none.png")
        overlay_path = next(p for p in paths if p.parent.name == "vs_baseline")
        baseline, overlay = snapshots[baseline_path], snapshots[overlay_path]
        self.assertIn("Stable Diffusion 1.4", baseline["title"])
        self.assertNotIn("prompt_v2", baseline["title"])
        np.testing.assert_array_equal(baseline["histograms"][0].values,
                                      overlay["histograms"][0].values)
        self.assertEqual(np.count_nonzero(overlay["histograms"][0].values), 3)
        self.assertEqual(baseline["xlim"], overlay["xlim"])
        self.assertEqual(baseline["ylim"], overlay["ylim"])
        for panel in snapshots.values():
            for histogram in panel["histograms"]:
                self.assertAlmostEqual(histogram.values.sum(), 100)

    def test_invalid_inputs_fail_before_exporting_figures(self):
        missing = self.data.loc[~(self.data.generator.eq("a") & self.data.modifier_name.eq("none"))]
        duplicate = pd.concat([self.data, self.data.iloc[:1]], ignore_index=True)
        for bad in [missing, duplicate, self.data.assign(quality=float("nan")),
                    self.data.assign(quality=float("inf"))]:
            with self.subTest(), self.assertRaises(ValueError):
                save_distribution_plots(bad, ["quality"], self.root)
        for bins in [0, -1, 1.5, True]:
            with self.subTest(bins=bins), self.assertRaises(ValueError):
                save_distribution_plots(self.data, ["quality"], self.root, bins=bins)
        self.assertFalse(list(self.root.rglob("*.png")))

    def test_m3_prompt_modes_are_saved_in_separate_folders(self):
        data = self.data[self.data.generator.eq("a")].copy()
        data["m3_quality_full_prompt"] = data.quality
        data["m3_quality_base_prompt"] = data.quality + 0.5

        def check_prompt_label(fig, path, **kwargs):
            mode = Path(path).relative_to(self.root).parts[1]
            labels = [label.get_text() for label in fig.axes[0].texts]
            self.assertEqual(labels, ["Full prompt"] if mode == "full_prompt" else [])

        with patch.object(Figure, "savefig", check_prompt_label):
            paths = save_distribution_plots(
                data, ["m3_quality_full_prompt", "m3_quality_base_prompt"],
                self.root, standalone=True)
        self.assertEqual(len(paths), 6)
        for mode in ("full_prompt", "base_prompt"):
            selected = [p for p in paths if p.relative_to(self.root).parts[1] == mode]
            self.assertEqual(len(selected), 3)
            self.assertEqual({p.parent.name for p in selected}, {"by_category", "vs_baseline"})


if __name__ == "__main__":
    unittest.main()
