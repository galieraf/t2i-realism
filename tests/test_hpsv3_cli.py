"""CPU checks for the HPSv3 CLI; no model loading or Slurm submission."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("evaluate_hpsv3", ROOT / "src/evaluate_hpsv3.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class HpsCliTests(unittest.TestCase):
    def test_defaults_and_invalid_options(self):
        args = cli.parse_args([])
        self.assertEqual(args.batch_size, 1)
        self.assertEqual(args.model_dtype, "bfloat16")
        with self.assertRaises(SystemExit):
            cli.parse_args(["--batch-size", "0"])
        with self.assertRaises(SystemExit):
            cli.parse_args(["--dry-run", "--rebuild-reports-only"])

    def test_rebuild_both_protocols_and_legacy_without_gpu(self):
        import sys
        sys.path.insert(0, str(ROOT / "src"))
        self.addCleanup(sys.path.remove, str(ROOT / "src"))
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            data = pd.DataFrame([
                dict(generator="a", model="a", image_path=f"{modifier}.png",
                     base_prompt_id=0, seed=1000, modifier_name=modifier,
                     hps_full_prompt=full, hps_base_prompt=base)
                for modifier, full, base in [("none", 10, 10), ("lighting", 14, 8)]
            ])
            for legacy in (False, True):
                saved = data.drop(columns="hps_base_prompt") if legacy else data
                saved.to_csv(out / "per_image_scores.csv", index=False)
                cli.run(cli.parse_args(["--output-dir", str(out), "--no-plots",
                                        "--rebuild-reports-only"]))
                deltas = pd.read_csv(out / "mean_deltas.csv").set_index("metric")
                self.assertEqual(deltas.loc["hps_full_prompt", "mean_delta"], 4)
                if legacy:
                    self.assertEqual(len(deltas), 1)
                else:
                    self.assertEqual(deltas.loc["hps_base_prompt", "mean_delta"], -2)
                self.assertFalse((out / "scores.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
