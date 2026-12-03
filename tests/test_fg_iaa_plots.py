"""Check histogram data and dispatch only; never render or save figures."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
import fg_iaa_plots as plots
import rebuild_fg_iaa_plots as rebuild


class FgPlotsTests(unittest.TestCase):
    def fixtures(self):
        solo = pd.DataFrame([
            dict(generator="g", model="m", base_prompt_id=base, seed=1,
                 image_path=f"{base}-{modifier}", modifier_name=modifier, fg_iaa_score=score)
            for base, modifier, score in [(0, "none", 5), (0, "lighting", 6),
                                         (1, "none", 9)]
        ])
        pairwise = pd.DataFrame([
            dict(generator="g", model="m", base_prompt_id=base, seed=1, split="test",
                 modifier_name=modifier, modified_score=modified, baseline_score=baseline,
                 delta=999)
            for base, modifier, modified, baseline in [(0, "lighting", 4, 7),
                                                      (0, "detail", 8, 8)]
        ])
        return solo, pairwise

    def test_matched_baselines_and_actual_pair_deltas(self):
        solo, pairwise = self.fixtures()
        data = plots.prepare_plot_data(solo, pairwise)
        self.assertEqual(len(data), 3)
        single = data.loc[data['mode'].eq('solo')].iloc[0]
        self.assertEqual(single.baseline_score, 5)  # Unmatched baseline 9 is excluded.
        self.assertEqual(single.delta, 1)
        pairs = data.loc[data['mode'].eq('pairwise')].set_index('modifier_name')
        self.assertEqual(pairs.loc['lighting', 'baseline_score'], 7)
        self.assertEqual(pairs.loc['detail', 'baseline_score'], 8)
        self.assertEqual(pairs.loc['lighting', 'delta'], -3)  # Ignore stale delta=999.

    def test_percentages_and_axes_shared_across_modes_and_modifiers(self):
        specs = plots.histogram_specs(plots.prepare_plot_data(*self.fixtures()), bins=6)
        for spec in specs:
            for key in ['modified_percent', 'baseline_percent', 'delta_percent']:
                self.assertAlmostEqual(spec[key].sum(), 100)
            np.testing.assert_array_equal(spec['score_edges'], specs[0]['score_edges'])
            np.testing.assert_array_equal(spec['delta_edges'], specs[0]['delta_edges'])
            self.assertEqual(spec['score_ymax'], specs[0]['score_ymax'])
            self.assertEqual(spec['delta_ymax'], specs[0]['delta_ymax'])
            self.assertAlmostEqual(spec['delta_edges'][0], -spec['delta_edges'][-1])
        solo = next(s for s in specs if s['mode'] == 'solo')
        self.assertEqual(solo['mean_delta'], 1)
        self.assertEqual(solo['positive_delta'], 1)

    def test_validation(self):
        solo, pairwise = self.fixtures()
        with self.assertRaisesRegex(ValueError, 'unique'):
            plots.prepare_plot_data(pairwise=pd.concat([pairwise, pairwise]))
        pairwise['modified_score'] = pairwise.modified_score.astype(float)
        pairwise.loc[0, 'modified_score'] = float('inf')
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            plots.prepare_plot_data(pairwise=pairwise)
        data = plots.prepare_plot_data(solo=solo)
        with self.assertRaisesRegex(ValueError, 'bins'):
            plots.histogram_specs(data, bins=0)

    def test_rebuild_routes_all_plot_sets_without_rendering(self):
        solo, pairwise = self.fixtures()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'pairwise').mkdir()
            solo.to_csv(root / 'per_image_scores.csv', index=False)
            pairwise.to_csv(root / 'pairwise/per_pair_scores.csv', index=False)
            with patch.object(plots, 'render_plot') as render:
                rebuild.main(['--output-dir', folder])
                self.assertEqual(render.call_count, 9)
                kinds = {(call.args[0]['mode'], call.args[1]) for call in render.call_args_list}
                self.assertEqual(kinds, {('solo', 'vs_baseline'), ('solo', 'deltas'),
                                         ('pairwise', 'vs_baseline'), ('pairwise', 'deltas'),
                                         ('solo', 'scatter'), ('pairwise', 'scatter')})
                for call in render.call_args_list:
                    self.assertIn(call.args[0]['mode'], call.args[2].parts)
            self.assertFalse(list(root.rglob('*.png')))
            self.assertFalse(list(root.rglob('*.pdf')))
            self.assertFalse((root / 'plots').exists())


if __name__ == '__main__':
    unittest.main()
