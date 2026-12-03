"""Exercise the adapter and cache orchestration without torch, weights or notebooks."""
import ast
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
import m3_agiqa_utils as m3
from image_scoring_utils import save_reports


class M3AdapterTests(unittest.TestCase):
    def test_upstream_errors_propagate_instead_of_becoming_scores(self):
        source = '''
from wrapper import Wrapper
from mamba_ssm import Mamba, Mamba2
from torchtune.modules import RMSNorm
def analyze_single_image(fail):
    try:
        if fail:
            raise ValueError("broken prediction")
        return 3.5
    except Exception:
        return 0.0
'''
        tree = m3.inference_source(source, filename="fixture.py")
        self.assertFalse(any(isinstance(n, ast.ImportFrom) for n in tree.body))
        namespace = {}
        exec(compile(tree, "fixture.py", "exec"), namespace)
        self.assertEqual(namespace["analyze_single_image"](False), 3.5)
        with self.assertRaisesRegex(ValueError, "broken prediction"):
            namespace["analyze_single_image"](True)

    def test_only_frozen_backbone_keys_may_be_missing(self):
        m3.validate_head_keys(types.SimpleNamespace(missing_keys=["model.llm.weight"],
                                                    unexpected_keys=[]))
        for missing, unexpected in [(["W.weight"], []), ([], ["unknown_head.weight"])]:
            with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
                m3.validate_head_keys(types.SimpleNamespace(missing_keys=missing,
                                                            unexpected_keys=unexpected))

    def test_metric_selection_is_explicit_and_validated(self):
        self.assertEqual(m3.metric_columns(["quality"], ["full_prompt", "base_prompt"]),
                         ["m3_quality_full_prompt", "m3_quality_base_prompt"])
        for aspects, modes in [([], ["full_prompt"]), (["quality"], []),
                               (["quality", "quality"], ["full_prompt"]),
                               (["quality"], ["wrong"]), (["wrong"], ["full_prompt"])]:
            with self.assertRaises(ValueError):
                m3.metric_columns(aspects, modes)

    def test_passes_resume_and_export_only_three_combined_csvs(self):
        data = pd.DataFrame([
            dict(generator=g, model=g, image_path=f"{g}-{modifier}.png",
                 base_prompt_id=0, seed=1, modifier_name=modifier,
                 sample_key=f"{g}-{modifier}", prompt="scene" + suffix, base_prompt="scene")
            for g in ["a", "b"]
            for modifier, suffix in [("none", ""), ("lighting", ", light")]
        ])
        calls, closed = [], []

        class FakeScorer:
            def __init__(self, repo, aspect, offline=False):
                self.aspect = aspect

            def score_batch(self, batch, mode):
                calls.extend((self.aspect, mode, getattr(row, m3.PROMPT_FIELDS[mode]))
                             for row in batch.itertuples())
                offset = 1 if self.aspect == "quality" else 3
                values = [offset + (0.5 if row.modifier_name != "none" else 0)
                          for row in batch.itertuples()]
                return {f"m3_{self.aspect}_{mode}": values}

            def close(self):
                closed.append(self.aspect)

        aspects = ["quality", "authenticity"]
        modes = ["full_prompt", "base_prompt"]
        columns = m3.metric_columns(aspects, modes)
        with tempfile.TemporaryDirectory() as tmp, patch.object(m3, "AspectScorer", FakeScorer):
            result = m3.score_aspects(data, aspects, modes, tmp, tmp, {"version": 1})
            self.assertEqual(len(calls), 16)
            self.assertEqual(closed, aspects)
            self.assertTrue(all(prompt == "scene" for _, mode, prompt in calls
                                if mode == "base_prompt"))
            self.assertIn(("quality", "full_prompt", "scene, light"), calls)
            # Reordered metadata still joins scores by identity; cached passes never score again.
            resumed = m3.score_aspects(data.iloc[::-1], aspects, modes, tmp, tmp, {"version": 1})
            self.assertEqual(len(calls), 16)
            pd.testing.assert_frame_equal(result.sort_values("sample_key").reset_index(drop=True),
                                          resumed.sort_values("sample_key").reset_index(drop=True))
            self.assertFalse(list(Path(tmp).rglob("*.csv")))
            means, deltas = save_reports(result, columns, columns, tmp)
            self.assertEqual(set(means.metric), set(columns))
            self.assertTrue(deltas.mean_delta.eq(0.5).all())
            self.assertEqual({p.name for p in Path(tmp).rglob("*.csv")},
                             {"per_image_scores.csv", "mean_scores.csv", "mean_deltas.csv"})
            with self.assertRaisesRegex(ValueError, "config changed"):
                m3.score_aspects(data, aspects, modes, tmp, tmp, {"version": 2})

    def test_failed_pass_keeps_earlier_images_and_releases_the_model(self):
        data = pd.DataFrame([
            dict(generator="g", model="g", image_path=f"{i}.png", base_prompt_id=i,
                 seed=0, modifier_name="none", sample_key=str(i)) for i in range(2)])
        calls, closed = [], []
        fail = True

        class FakeScorer:
            def __init__(self, *args, **kwargs):
                pass

            def score_batch(self, batch, mode):
                key = batch.iloc[0].sample_key
                calls.append(key)
                if key == "1" and fail:
                    raise ValueError("inference failed")
                return {"m3_quality_full_prompt": [2.5]}

            def close(self):
                closed.append(True)

        with tempfile.TemporaryDirectory() as tmp, patch.object(m3, "AspectScorer", FakeScorer):
            with self.assertRaisesRegex(ValueError, "inference failed"):
                m3.score_aspects(data, ["quality"], ["full_prompt"], tmp, tmp, {})
            self.assertEqual(closed, [True])
            fail = False
            result = m3.score_aspects(data, ["quality"], ["full_prompt"], tmp, tmp, {})
            self.assertEqual(calls, ["0", "1", "1"])
            self.assertTrue(result.m3_quality_full_prompt.eq(2.5).all())


if __name__ == "__main__":
    unittest.main()
