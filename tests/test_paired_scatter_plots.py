"""Verify exact scatter coordinates, reference geometry, exports and CLI routing."""
from contextlib import ExitStack
import importlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'evaluation'))
import image_scoring_utils as plots
import fg_iaa_plots as fg


class PairedScatterTests(unittest.TestCase):
    def data(self, metric='aesthetic_score'):
        return pd.DataFrame([
            dict(generator='g', model='org/model', base_prompt_id=base, seed=1,
                 image_path=f'{base}-{modifier}', modifier_name=modifier, **{metric: score})
            for base, modifier, score in [(0, 'none', 5), (0, 'lighting', 6),
                                         (1, 'none', 9), (1, 'lighting', 7),
                                         (0, 'detail_quality', 5), (2, 'none', 100)]
        ])

    def test_coordinates_identity_shared_limits_and_exports(self):
        snapshots = {}
        original = Figure.savefig

        def capture(fig, path, **kwargs):
            if Path(path).suffix == '.png':
                ax = fig.axes[0]
                snapshots[Path(path).stem] = dict(
                    points=ax.collections[0].get_offsets().copy(),
                    xlim=ax.get_xlim(), ylim=ax.get_ylim())
                np.testing.assert_array_equal(ax.lines[0].get_xdata(), ax.lines[0].get_ydata())
                np.testing.assert_array_equal(ax.lines[0].get_xdata(), ax.get_xlim())
                self.assertEqual(ax.get_aspect(), 1)
                self.assertEqual('LAION aesthetic score — base prompt', ax.get_xlabel())
                self.assertTrue(ax.get_title().endswith(' vs base prompt'))
                self.assertIn('with modifier', ax.get_ylabel())
                self.assertIn('Mean Δ: -0.500' if Path(path).stem == 'lighting'
                              else 'Mean Δ: +0.000', ax.texts[0].get_text())
            original(fig, path, **kwargs)

        with tempfile.TemporaryDirectory() as folder, patch.object(Figure, 'savefig', capture):
            paths = plots.save_paired_scatter_plots(self.data(), ['aesthetic_score'], folder, dpi=40)
            self.assertEqual(len(paths), 2)
            for path in paths:
                self.assertEqual(path.parent.name, 'scatter')
                self.assertIn('model=org%2Fmodel', path.parts)
                self.assertTrue(path.read_bytes().startswith(b'\x89PNG'))
                self.assertTrue(path.with_suffix('.pdf').read_bytes().startswith(b'%PDF'))
            self.assertFalse(list(Path(folder).rglob('*.csv')))
        np.testing.assert_array_equal(snapshots['lighting']['points'], [[5, 6], [9, 7]])
        self.assertEqual(snapshots['lighting']['xlim'], snapshots['lighting']['ylim'])
        self.assertEqual(snapshots['lighting']['xlim'], snapshots['detail_quality']['xlim'])
        self.assertLess(snapshots['lighting']['xlim'][1], 100)  # Unmatched baseline excluded.

    def test_validation_constant_scores_and_prompt_modes(self):
        with tempfile.TemporaryDirectory() as folder:
            data = self.data('m3_quality_base_prompt')
            data['m3_quality_base_prompt'] = 2
            with patch.object(plots, 'render_paired_scatter') as render:
                paths = plots.save_paired_scatter_plots(data, ['m3_quality_base_prompt'], folder)
                self.assertIn('base_prompt', paths[0].parts)
                self.assertEqual(render.call_args.args[1], (1.5, 2.5))
                self.assertEqual(render.call_args.args[4], 'M3-AGIQA quality score')
            for invalid in [self.data().query('modifier_name != "none"'),
                            self.data().assign(aesthetic_score=float('nan')),
                            pd.concat([self.data(), self.data().iloc[:1]])]:
                with self.assertRaises(ValueError):
                    plots.save_paired_scatter_plots(invalid, ['aesthetic_score'], folder)
            self.assertEqual(plots.save_paired_scatter_plots(
                self.data().query('modifier_name == "none"'), ['aesthetic_score'], folder), [])
            self.assertFalse(list(Path(folder).rglob('*.png')))

    def test_pairwise_uses_own_baseline_and_scatter_only(self):
        pairs = pd.DataFrame([dict(generator='g', model='m', base_prompt_id=0, seed=1,
                                   modifier_name='lighting', baseline_score=8,
                                   modified_score=4, delta=999)])
        with tempfile.TemporaryDirectory() as folder, patch.object(fg, 'render_paired_scatter') as render:
            paths = fg.save_fg_iaa_plots(folder, pairwise=pairs, scatter_only=True)
            self.assertEqual(len(paths), 1)
            self.assertIn('pairwise', paths[0].parts)
            self.assertEqual(paths[0].parent.name, 'scatter')
            self.assertEqual(render.call_args.args[0].baseline_score.tolist(), [8])
            self.assertEqual(render.call_args.args[0].modified_score.tolist(), [4])

    def test_scatter_only_clis_skip_histograms(self):
        for name, metrics in [
                ('laion_aesthetic', ['aesthetic_score']),
                ('hpsv3', ['hps_full_prompt', 'hps_base_prompt']),
                ('clip_correspondence', ['clip_sim_full', 'clip_sim_base']),
                ('m3_agiqa', ['m3_quality_full_prompt', 'm3_quality_base_prompt'])]:
            module = importlib.import_module(f'rebuild_{name}_plots')
            data = self.data(metrics[0])
            for metric in metrics[1:]:
                data[metric] = data[metrics[0]]
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
                data.to_csv(Path(folder) / 'per_image_scores.csv', index=False)
                score = stack.enter_context(patch.object(module, 'save_distribution_plots'))
                delta = stack.enter_context(patch.object(module, 'save_delta_distribution_plots'))
                scatter = stack.enter_context(patch.object(module, 'save_paired_scatter_plots', return_value=[]))
                stack.enter_context(patch.object(sys, 'argv', ['rebuild', '--output-dir', folder, '--scatter-only']))
                module.main()
                score.assert_not_called()
                delta.assert_not_called()
                scatter.assert_called_once()
                self.assertEqual(set(scatter.call_args.args[1]), set(metrics))


if __name__ == '__main__':
    unittest.main()
