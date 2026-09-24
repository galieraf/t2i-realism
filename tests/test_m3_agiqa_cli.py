"""Check batch execution and resume without GPU, upstream source or weights."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import evaluate_m3_agiqa as cli


class BatchTests(unittest.TestCase):
    def test_independent_aspects_resume_and_rebuild_without_models(self):
        data = pd.DataFrame([
            dict(generator="g", model="model", image_path=f"{modifier}.png",
                 base_prompt_id=0, seed=1, modifier_name=modifier,
                 sample_key=modifier, prompt="scene", base_prompt="scene")
            for modifier in ("none", "lighting")
        ])
        calls = []

        class FakeScorer:
            def __init__(self, repo, aspect, offline=False):
                self.aspect = aspect

            def score_batch(self, batch, mode):
                calls.append(self.aspect)
                return {f"m3_{self.aspect}_{mode}": [3.0] * len(batch)}

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src").mkdir()
            (root / "src/m3_agiqa_utils.py").write_text("# fixture")
            for aspect in cli.ASPECTS:
                args = cli.parse_args(["--project-root", tmp, "--aspect", aspect, "--no-plots"])
                with patch("image_scoring_utils.load_metadata", return_value=data), \
                     patch.object(cli, "validate_environment", return_value={}), \
                     patch.object(cli, "prepare_source"), \
                     patch("m3_agiqa_utils.AspectScorer", FakeScorer):
                    cli.run(args)
                    previous_calls = len(calls)
                    cli.run(args)
                    self.assertEqual(len(calls), previous_calls)
                output = root / "outputs/image_scores/m3_agiqa_jobs" / aspect
                self.assertEqual({p.name for p in output.glob("*.csv")},
                                 {"per_image_scores.csv", "mean_scores.csv", "mean_deltas.csv"})
                scores = pd.read_csv(output / "per_image_scores.csv")
                self.assertEqual([c for c in scores if c.startswith("m3_")],
                                 [f"m3_{aspect}_full_prompt"])
                args.rebuild_reports_only = True
                with patch.object(cli, "validate_environment", side_effect=AssertionError), \
                     patch.object(cli, "prepare_source", side_effect=AssertionError), \
                     patch("image_scoring_utils.load_metadata", side_effect=AssertionError), \
                     patch("m3_agiqa_utils.score_aspects", side_effect=AssertionError):
                    cli.run(args)
            self.assertEqual(calls, [a for a in cli.ASPECTS for _ in range(2)])

    def test_same_output_rejects_concurrent_writer(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp) / ".run.lock"
            with cli.file_lock(lock):
                with self.assertRaisesRegex(RuntimeError, "Another job"):
                    with cli.file_lock(lock):
                        self.fail("Acquired occupied lock")
            with cli.file_lock(lock):
                pass

    def test_dry_run_does_not_touch_gpu_or_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = cli.parse_args(["--project-root", tmp, "--dry-run"])
            data = pd.DataFrame([{"generator": "g", "modifier_name": "none"}])
            with patch("image_scoring_utils.load_metadata", return_value=data), \
                 patch.object(cli, "validate_environment", side_effect=AssertionError):
                cli.run(args)
            self.assertFalse((Path(tmp) / "outputs").exists())


if __name__ == "__main__":
    unittest.main()
