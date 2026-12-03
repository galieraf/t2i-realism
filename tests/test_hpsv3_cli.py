"""CPU checks for the HPSv3 CLI; no model loading or Slurm submission."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("evaluate_hpsv3", ROOT / "evaluation/evaluate_hpsv3.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class HpsCliTests(unittest.TestCase):
    def test_base_only_scoring_resume_and_reports(self):
        import sys
        import json
        sys.path.insert(0, str(ROOT / "evaluation"))
        self.addCleanup(sys.path.remove, str(ROOT / "evaluation"))
        data = pd.DataFrame([
            dict(generator="a", model="a", image_path=f"{modifier}.png",
                 base_prompt_id=0, seed=1000, modifier_name=modifier,
                 sample_key=modifier, base_prompt="scene", prompt=text)
            for modifier, text in [("none", "scene"), ("lighting", "scene with modifier")]
        ])
        calls = []
        def reward(batch, column):
            self.assertEqual(column, "base_prompt")
            self.assertEqual(batch[column].tolist(), ["scene", "scene"])
            calls.append(len(batch))
            return [10., 8.]
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            scored = cli.score_base_only(data, reward, out, {"scorer": "hpsv3"}, 2)
            cli.score_base_only(data, reward, out, {"scorer": "hpsv3"}, 2)
            self.assertEqual(calls, [2])
            self.assertNotIn("hps_full_prompt", scored)
            self.assertEqual(json.loads((out / "run_config.json").read_text())["text_protocols"],
                             ["base_prompt"])
            scored.to_csv(out / "per_image_scores.csv", index=False)
            cli.run(cli.parse_args(["--base-only", "--output-dir", folder,
                                    "--rebuild-reports-only", "--no-plots"]))
            deltas = pd.read_csv(out / "mean_deltas.csv")
            self.assertEqual(deltas.metric.tolist(), ["hps_base_prompt"])
            self.assertEqual(deltas.mean_delta.tolist(), [-2.])

    def test_plot_dispatch_uses_both_prompt_modes_without_rendering(self):
        import sys
        sys.path.insert(0, str(ROOT / "evaluation"))
        self.addCleanup(sys.path.remove, str(ROOT / "evaluation"))
        rebuild_spec = importlib.util.spec_from_file_location(
            "rebuild_hpsv3_plots", ROOT / "evaluation/rebuild_hpsv3_plots.py")
        rebuild = importlib.util.module_from_spec(rebuild_spec)
        rebuild_spec.loader.exec_module(rebuild)
        from image_scoring_utils import HPS_PROMPT_MODES, paired_score_deltas
        self.assertEqual(HPS_PROMPT_MODES,
                         {"hps_full_prompt": "full_prompt", "hps_base_prompt": "base_prompt"})
        with tempfile.TemporaryDirectory() as folder:
            data = pd.DataFrame([
                dict(generator="a", model="a", image_path=f"{modifier}.png",
                     base_prompt_id=0, seed=1000, modifier_name=modifier,
                     hps_full_prompt=full, hps_base_prompt=base)
                for modifier, full, base in [("none", 10, 10), ("lighting", 14, 8)]
            ])
            for columns in (["hps_full_prompt", "hps_base_prompt"], ["hps_base_prompt"]):
                saved = data.drop(columns="hps_full_prompt") if len(columns) == 1 else data
                saved.to_csv(Path(folder) / "per_image_scores.csv", index=False)
                pairs = paired_score_deltas(saved, columns)
                self.assertEqual(pairs.set_index("metric").delta.to_dict(),
                                 {c: 4 if c == "hps_full_prompt" else -2 for c in columns})
                # Replace all plotting entrypoints: no figures are constructed or saved.
                with patch.object(rebuild, "save_distribution_plots", return_value=[]) as scores, \
                        patch.object(rebuild, "save_delta_distribution_plots", return_value=[]) as deltas, \
                        patch.object(rebuild, "save_paired_scatter_plots", return_value=[]) as scatters, \
                        patch.object(sys, "argv", ["rebuild", "--output-dir", folder]):
                    rebuild.main()
                    self.assertEqual(scores.call_args.args[1], columns)
                    self.assertEqual(deltas.call_args.args[1], columns)
                    self.assertEqual(scatters.call_args.args[1], columns)
                with patch("image_scoring_utils.save_distribution_plots", return_value=[]) as scores, \
                        patch("image_scoring_utils.save_delta_distribution_plots", return_value=[]) as deltas, \
                        patch("image_scoring_utils.save_paired_scatter_plots", return_value=[]) as scatters:
                    cli.run(cli.parse_args(["--output-dir", folder, "--rebuild-reports-only"]
                                           + (["--base-only"] if len(columns) == 1 else [])))
                    self.assertEqual(scores.call_args.args[1], columns)
                    self.assertEqual(deltas.call_args.args[1], columns)
                    self.assertEqual(scatters.call_args.args[1], columns)
            self.assertFalse(list(Path(folder).rglob("*.png")))
            self.assertFalse(list(Path(folder).rglob("*.pdf")))

    def test_defaults_and_invalid_options(self):
        args = cli.parse_args([])
        self.assertEqual(args.batch_size, 1)
        self.assertEqual(args.model_dtype, "bfloat16")
        with self.assertRaises(SystemExit):
            cli.parse_args(["--batch-size", "0"])
        with self.assertRaises(SystemExit):
            cli.parse_args(["--dry-run", "--rebuild-reports-only"])

    def test_rebuild_requires_both_protocols_without_gpu(self):
        import sys
        sys.path.insert(0, str(ROOT / "evaluation"))
        self.addCleanup(sys.path.remove, str(ROOT / "evaluation"))
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            data = pd.DataFrame([
                dict(generator="a", model="a", image_path=f"{modifier}.png",
                     base_prompt_id=0, seed=1000, modifier_name=modifier,
                     hps_full_prompt=full, hps_base_prompt=base)
                for modifier, full, base in [("none", 10, 10), ("lighting", 14, 8)]
            ])
            data.to_csv(out / "per_image_scores.csv", index=False)
            cli.run(cli.parse_args(["--output-dir", str(out), "--no-plots",
                                    "--rebuild-reports-only"]))
            deltas = pd.read_csv(out / "mean_deltas.csv").set_index("metric")
            self.assertEqual(deltas.loc["hps_full_prompt", "mean_delta"], 4)
            self.assertEqual(deltas.loc["hps_base_prompt", "mean_delta"], -2)
            for missing in ["hps_base_prompt", "hps_full_prompt"]:
                data.drop(columns=missing).to_csv(out / "per_image_scores.csv", index=False)
                with self.assertRaisesRegex(ValueError, "requires both prompt modes"):
                    cli.run(cli.parse_args(["--output-dir", str(out), "--no-plots",
                                            "--rebuild-reports-only"]))
            self.assertFalse((out / "scores.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
