"""Check batch execution and resume without GPU, upstream source or weights."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
import evaluate_m3_agiqa as cli


class BatchTests(unittest.TestCase):
    def test_rebuild_separate_mode_and_aspect_folders_without_rendering(self):
        import rebuild_m3_agiqa_plots as rebuild
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder, mode in [("full_prompts", "full_prompt"), ("base_prompt", "base_prompt")]:
                for aspect in cli.ASPECTS:
                    output = root / folder / aspect
                    output.mkdir(parents=True)
                    pd.DataFrame([
                        dict(generator="g", model="model", image_path=f"{modifier}.png",
                             base_prompt_id=0, seed=1, modifier_name=modifier,
                             **{f"m3_{aspect}_{mode}": 2 + (modifier != "none")})
                        for modifier in ["none", "lighting"]
                    ]).to_csv(output / "per_image_scores.csv", index=False)
            with patch.object(rebuild, "save_distribution_plots", return_value=[]) as scores, \
                    patch.object(rebuild, "save_delta_distribution_plots", return_value=[]) as deltas, \
                    patch.object(rebuild, "save_paired_scatter_plots", return_value=[]) as scatters, \
                    patch.object(sys, "argv", ["rebuild", "--output-dir", tmp]):
                rebuild.main()
                self.assertEqual(scores.call_count, 6)
                self.assertEqual(deltas.call_count, 6)
                self.assertEqual(scatters.call_count, 6)
                for call in deltas.call_args_list:
                    self.assertEqual(len(call.args[1]), 1)
                    mode = "full_prompt" if call.args[2].parent.name == "full_prompts" else "base_prompt"
                    self.assertTrue(call.args[1][0].endswith(mode))
            (root / "base_prompt/quality/per_image_scores.csv").unlink()
            with patch.object(rebuild, "save_distribution_plots") as scores, \
                    patch.object(sys, "argv", ["rebuild", "--output-dir", tmp]), \
                    self.assertRaisesRegex(ValueError, "Missing requested M3 prompt modes"):
                rebuild.main()
            scores.assert_not_called()
            with patch.object(rebuild, "save_distribution_plots", return_value=[]) as scores, \
                    patch.object(rebuild, "save_delta_distribution_plots", return_value=[]) as deltas, \
                    patch.object(rebuild, "save_paired_scatter_plots", return_value=[]) as scatters, \
                    patch.object(sys, "argv", ["rebuild", "--output-dir", tmp,
                                               "--prompt-modes", "full_prompt"]):
                rebuild.main()
                self.assertEqual(scores.call_count, 3)
                self.assertEqual(deltas.call_count, 3)
                self.assertEqual(scatters.call_count, 3)
            self.assertFalse(list(root.rglob("*.png")))
            self.assertFalse(list(root.rglob("*.pdf")))

    def test_all_aspects_and_prompt_modes_dispatch_without_plotting(self):
        import rebuild_m3_agiqa_plots as rebuild
        from image_scoring_utils import paired_score_deltas, TEXT_PROMPT_MODES
        columns = cli.metric_columns(cli.ASPECTS, ["full_prompt", "base_prompt"])
        data = pd.DataFrame([
            dict(generator="g", model="model", image_path=f"{modifier}.png",
                 base_prompt_id=0, seed=1, modifier_name=modifier,
                 **{column: 2.0 + (0 if modifier == "none" else
                                  (1 if column.endswith("full_prompt") else -1))
                    for column in columns})
            for modifier in ("none", "lighting")
        ])
        paired = paired_score_deltas(data, columns)
        self.assertEqual(len(paired), 6)
        for row in paired.itertuples():
            self.assertEqual(row.delta, 1 if row.metric.endswith("full_prompt") else -1)
            self.assertIn(TEXT_PROMPT_MODES[row.metric], ["full_prompt", "base_prompt"])
        with tempfile.TemporaryDirectory() as tmp:
            data.to_csv(Path(tmp) / "per_image_scores.csv", index=False)
            with patch.object(rebuild, "save_distribution_plots", return_value=[]) as scores, \
                    patch.object(rebuild, "save_delta_distribution_plots", return_value=[]) as deltas, \
                    patch.object(rebuild, "save_paired_scatter_plots", return_value=[]) as scatters, \
                    patch.object(sys, "argv", ["rebuild", "--output-dir", tmp]):
                rebuild.main()
                self.assertEqual(scores.call_args.args[1], columns)
                self.assertEqual(deltas.call_args.args[1], columns)
            args = cli.parse_args(["--output-dir", tmp, "--prompt-modes", "full_prompt",
                                   "base_prompt", "--rebuild-reports-only"])
            with patch("image_scoring_utils.save_distribution_plots", return_value=[]) as scores, \
                    patch("image_scoring_utils.save_delta_distribution_plots", return_value=[]) as deltas, \
                    patch("image_scoring_utils.save_paired_scatter_plots", return_value=[]) as scatters:
                cli.run(args)
                self.assertEqual(scores.call_args.args[1], columns)
                self.assertEqual(deltas.call_args.args[1], columns)
                self.assertEqual(scatters.call_args.args[1], columns)
            data.drop(columns="m3_quality_base_prompt").to_csv(
                Path(tmp) / "per_image_scores.csv", index=False)
            with patch.object(rebuild, "save_distribution_plots") as scores, \
                    patch.object(sys, "argv", ["rebuild", "--output-dir", tmp]), \
                    self.assertRaisesRegex(ValueError, "Missing requested M3 prompt modes"):
                rebuild.main()
            scores.assert_not_called()
            self.assertFalse(list(Path(tmp).rglob("*.png")))
            self.assertFalse(list(Path(tmp).rglob("*.pdf")))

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
            (root / "evaluation").mkdir()
            (root / "evaluation/m3_agiqa_utils.py").write_text("# fixture")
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
                output = root / "outputs/image_scores/m3_agiqa_jobs/full_prompts" / aspect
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
