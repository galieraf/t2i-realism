"""Verify pair matching, cache invalidation and reports without model inference."""
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from fg_iaa_pairwise import build_pairs, save_pair_reports, PAIR_SCORE_COLUMNS
from image_scoring_utils import score_dataset


class PairwiseTests(unittest.TestCase):
    def manifest(self):
        return pd.DataFrame([
            dict(generator="g", model="m", base_prompt_id=1, seed=seed, split=split,
                 modifier_name=modifier, image_path=f"{split}/{modifier}.png",
                 resolved_image_path=f"/images/{split}/{modifier}.png",
                 sample_key=f"{split}-{modifier}")
            for seed, split in [(10, "train"), (20, "test")]
            for modifier in ["none", "lighting", "detail"]
        ])

    def test_matching_and_stable_seeds(self):
        data = self.manifest()
        pairs = build_pairs(data, 2026)
        self.assertEqual(len(pairs), 4)
        self.assertTrue(pairs.baseline_image_path.eq(pairs.split + "/none.png").all())
        reordered = build_pairs(data.sample(frac=1, random_state=7), 2026)
        pd.testing.assert_frame_equal(pairs, reordered)
        self.assertEqual(pairs.patch_seed.nunique(), 4)
        with self.assertRaisesRegex(ValueError, "matching baselines"):
            build_pairs(data.loc[data.sample_key.ne("test-none")], 2026)

    def test_resume_invalidates_both_sides(self):
        with tempfile.TemporaryDirectory() as folder:
            data = self.manifest()
            calls = []

            def scorer(batch):
                calls.extend(batch.pair_id)
                return {"modified_score": [6.] * len(batch),
                        "baseline_score": [5.] * len(batch)}

            def run(manifest):
                return score_dataset(build_pairs(manifest, 2026), scorer,
                                     PAIR_SCORE_COLUMNS, folder, {"mode": "pairwise"},
                                     batch_size=2, export_scores=False)

            run(data)
            self.assertEqual(len(calls), 4)
            run(data)
            self.assertEqual(len(calls), 4)
            data.loc[data.sample_key.eq("train-none"), "sample_key"] = "changed-base"
            run(data)
            self.assertEqual(len(calls), 6)
            data.loc[data.sample_key.eq("test-detail"), "sample_key"] = "changed-modifier"
            run(data)
            self.assertEqual(len(calls), 7)
            self.assertFalse((Path(folder) / "per_image_scores.csv").exists())

    def test_reports_rebuild_without_model(self):
        pairs = build_pairs(self.manifest(), 2026)
        pairs["baseline_score"] = [5., 6., 7., 8.]
        pairs["modified_score"] = pairs.baseline_score + [1., 0., -1., 2.]
        with tempfile.TemporaryDirectory() as folder:
            summary = save_pair_reports(pairs, folder).set_index("modifier_name")
            self.assertEqual(summary.loc["detail", "mean_delta"], 0.)
            self.assertEqual(summary.loc["detail", "win_rate"], .5)
            self.assertEqual(summary.loc["lighting", "mean_delta"], 1.)
            self.assertEqual(summary.loc["lighting", "tie_rate"], .5)
            saved = pd.read_csv(Path(folder) / "per_pair_scores.csv", keep_default_na=False)
            self.assertEqual(len(saved), 4)
            self.assertIn("split", saved)
            rebuilt = save_pair_reports(saved, folder).set_index("modifier_name")
            pd.testing.assert_frame_equal(summary, rebuilt)


if __name__ == "__main__":
    unittest.main()
