"""FG-IAA CLI validation and report rebuilding without model loading."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock
from types import SimpleNamespace

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
spec = importlib.util.spec_from_file_location("evaluate_fg_iaa", ROOT / "evaluation/evaluate_fg_iaa.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class FgCliTests(unittest.TestCase):
    def test_cuda_without_index_uses_current_visible_device(self):
        torch = Mock()
        torch.device.return_value = SimpleNamespace(type="cuda", index=None)
        torch.cuda.is_available.return_value = True
        torch.cuda.current_device.return_value = 0
        cli.configure_device(torch, "cuda")
        torch.cuda.set_device.assert_called_once_with(0)
        torch.cuda.get_device_name.assert_called_once_with(0)

        torch.reset_mock()
        torch.device.return_value = SimpleNamespace(type="cuda", index=1)
        cli.configure_device(torch, "cuda:1")
        torch.cuda.set_device.assert_called_once_with(1)
        torch.cuda.current_device.assert_not_called()

    def test_cpu_and_unavailable_cuda(self):
        torch = Mock()
        torch.device.return_value = SimpleNamespace(type="cpu", index=None)
        cli.configure_device(torch, "cpu")
        torch.cuda.set_device.assert_not_called()
        torch.device.return_value = SimpleNamespace(type="cuda", index=None)
        torch.cuda.is_available.return_value = False
        with self.assertRaisesRegex(RuntimeError, "CUDA is unavailable"):
            cli.configure_device(torch, "cuda")
        torch.cuda.set_device.assert_not_called()

    def test_options(self):
        args = cli.parse_args([])
        self.assertEqual(args.mode, "both")
        self.assertEqual(args.batch_size, 8)
        self.assertEqual(args.patch_seed, 2026)
        for options in [["--pair-batch-size", "0"],
                        ["--dry-run", "--rebuild-reports-only"],
                        ["--mode", "pairwise", "--save-solo-plots"]]:
            with self.assertRaises(SystemExit):
                cli.parse_args(options)

    def test_output_lock_rejects_concurrent_job(self):
        with tempfile.TemporaryDirectory() as folder:
            with cli.output_lock(Path(folder)):
                with self.assertRaisesRegex(RuntimeError, "Another CLI job"):
                    with cli.output_lock(Path(folder)):
                        pass

    def test_rebuild_selected_modes_without_model(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            pair_out = out / "pairwise"
            pair_out.mkdir()
            solo = pd.DataFrame([
                dict(generator="g", model="m", base_prompt_id=0, seed=1,
                     modifier_name=modifier, image_path=f"{modifier}.png", fg_iaa_score=score)
                for modifier, score in [("none", 5.), ("lighting", 6.)]
            ])
            solo.to_csv(out / "per_image_scores.csv", index=False)
            pairs = pd.DataFrame([dict(
                generator="g", model="m", base_prompt_id=0, seed=1, split="test",
                modifier_name="lighting", modified_image_path="lighting.png",
                baseline_image_path="none.png", pair_id="abc", patch_seed=2026,
                modified_score=7., baseline_score=5., delta=2.)])
            pairs.to_csv(pair_out / "per_pair_scores.csv", index=False)
            with patch("fg_iaa_plots.save_fg_iaa_plots") as plots:
                cli.run(cli.parse_args(["--output-dir", folder, "--rebuild-reports-only"]))
                plots.assert_not_called()
            self.assertEqual(pd.read_csv(out / "mean_deltas.csv").mean_delta.iloc[0], 1.)
            self.assertEqual(pd.read_csv(pair_out / "pair_summary.csv").mean_delta.iloc[0], 2.)
            self.assertFalse((out / "scores.jsonl").exists())
            self.assertFalse((pair_out / "scores.jsonl").exists())
            with patch("fg_iaa_plots.save_fg_iaa_plots", return_value=[]) as plots:
                cli.run(cli.parse_args(["--output-dir", folder, "--rebuild-reports-only",
                                        "--save-plots"]))
                self.assertIsNotNone(plots.call_args.kwargs["solo"])
                self.assertIsNotNone(plots.call_args.kwargs["pairwise"])
            # Pairwise-only rebuilding does not require any solo CSV.
            (out / "per_image_scores.csv").unlink()
            cli.run(cli.parse_args(["--output-dir", folder, "--mode", "pairwise",
                                    "--rebuild-reports-only"]))

    def test_dry_run_matches_pairs_without_touching_output(self):
        from fg_iaa_pairwise import build_pairs
        manifest = pd.DataFrame([
            dict(generator="g", model="m", base_prompt_id=0, seed=1, split="test",
                 modifier_name=modifier, image_path=f"{modifier}.png",
                 resolved_image_path=f"/{modifier}.png", sample_key=modifier)
            for modifier in ["none", "lighting"]
        ])
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "unused"
            with patch("image_scoring_utils.load_metadata", return_value=manifest), \
                    patch("fg_iaa_pairwise.build_pairs", wraps=build_pairs) as matcher:
                cli.run(cli.parse_args(["--output-dir", str(output), "--dry-run"]))
                matcher.assert_called_once()
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
