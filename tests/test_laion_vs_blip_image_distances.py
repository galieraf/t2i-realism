"""Paired caption-branch comparisons using synthetic saved features; no ML models."""
from contextlib import redirect_stdout
import builtins
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/laion_face"))
from laion_face_experiment import sha256_file
from plot_laion_vs_blip_image_distances import X, Y, build_comparison


class ComparisonFixture:
    def __init__(self, root):
        self.root = root
        self.laion, self.blip, self.output = (root / name for name in ("laion", "blip", "report"))
        protocol = {"model": "OpenAI CLIP ViT-B/32", "checkpoint_sha256": "synthetic",
                    "preprocessing": "test_rgb", "precision": "float32", "device": "cpu",
                    "versions": {"numpy": "test"}, "batch_size": 2}
        self.ids = [7, 3, 10]
        self.samples = ["0007", "0003", "0010"]
        features = np.asarray([[1., 0], [0, 1.], [-1., 0]], dtype=np.float32)
        for source, folder in (("laion", self.laion), ("blip", self.blip)):
            (folder / "embeddings").mkdir(parents=True)
            run = root / f"{source}_generation"
            run.mkdir()
            generation = {"model": "test_sd14", "generator": "SD1.4", "width": 512, "height": 512,
                          "seed_offset": 1000, "num_inference_steps": 50, "guidance_scale": 7.5,
                          "selection_sha256": source, "generator_script_sha256": "test_engine"}
            (run / "run_config.json").write_text(json.dumps(generation))
            config = {"protocol": protocol | {"implementation_sha256": {"evaluator": source}},
                      "base_prompt_ids": sorted(self.ids), "distance": "1 - cosine similarity",
                      "runs": [{"generator": "SD1.4", "directory": str(run),
                                "run_config_sha256": sha256_file(run / "run_config.json")}]}
            if source == "blip":
                config["caption_source"] = source
            (folder / "run_config.json").write_text(json.dumps(config))
            # Reference archive and CSV row orders intentionally differ across branches.
            order = [0, 1, 2] if source == "laion" else [2, 0, 1]
            np.savez(folder / "embeddings/real_images.npz", embeddings=features[order],
                     base_prompt_ids=np.asarray(self.ids)[order], sample_ids=np.asarray(self.samples)[order])
            distances = {7: .2, 3: .4, 10: .6} if source == "laion" else {7: .1, 3: .6, 10: .5}
            rows = [{"generator": "SD1.4", "model": "test_sd14", "modifier_name": category,
                     "base_prompt_id": base_id, "sample_id": self.samples[self.ids.index(base_id)],
                     "prompt_id": base_id * 7 + index, "seed": base_id + 1000,
                     "distance_generated_real_image": distances[base_id],
                     "safety_status": "blocked" if source == "blip" and base_id == 10 else "passed",
                     "generated_image_path": f"synthetic/{source}/{category}/{base_id}.png"}
                    for index, category in enumerate(("none", "lighting")) for base_id in self.ids]
            if source == "blip":
                rows = [{**row, "caption_source": "blip"} for row in reversed(rows)]
            pd.DataFrame(rows).to_csv(folder / "per_image_distances.csv", index=False)

    def run(self, **kwargs):
        with redirect_stdout(io.StringIO()):
            return build_comparison(self.laion, self.blip, self.output, dpi=40, **kwargs)

    def update_blip_csv(self, update):
        path = self.blip / "per_image_distances.csv"
        data = pd.read_csv(path, dtype={"sample_id": str})
        update(data).to_csv(path, index=False)


class ComparisonTests(unittest.TestCase):
    def test_saved_features_join_by_id_and_seed_with_dry_run_and_plots(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ComparisonFixture(Path(tmp))
            original_import = builtins.__import__

            def no_model_imports(name, *args, **kwargs):
                if name.split(".")[0] in {"torch", "clip", "transformers"}:
                    raise AssertionError(f"Plotting attempted to import {name}")
                return original_import(name, *args, **kwargs)

            with patch("builtins.__import__", side_effect=no_model_imports):
                paired, summary = fixture.run(dry_run=True)
                self.assertFalse(fixture.output.exists())
                self.assertEqual(summary, [])
                self.assertEqual(len(paired), 6)
                self.assertEqual(set(paired.sample_id), {"0007", "0003", "0010"})
                for row in paired.to_dict("records"):
                    self.assertEqual(row[X], {7: .2, 3: .4, 10: .6}[row["base_prompt_id"]])
                    self.assertEqual(row[Y], {7: .1, 3: .6, 10: .5}[row["base_prompt_id"]])
                _, summary = fixture.run()
            self.assertEqual(len(summary), 2)
            self.assertEqual(len(list(fixture.output.rglob("*.png"))), 2)
            self.assertEqual(len(list(fixture.output.rglob("*.pdf"))), 3)
            for row in summary:
                self.assertEqual(row["n"], 3)
                self.assertEqual(row["n_blocked_or_suspected"], 1)
                self.assertAlmostEqual(row["blip_closer_fraction"], 2 / 3)
                self.assertAlmostEqual(row["laion_closer_fraction"], 1 / 3)
                self.assertAlmostEqual(row["mean_blip_minus_laion"], 0)
                self.assertAlmostEqual(row["laion_distance_mean"], .4)
                self.assertAlmostEqual(row["blip_distance_mean"], .4)
            for name in ("paired_distances.csv", "summary.csv", "plot_index.csv", "run_config.json", "README.md"):
                self.assertTrue((fixture.output / name).is_file())

    def test_missing_duplicate_and_misidentified_pairs_are_rejected(self):
        mutations = [
            (lambda data: data.iloc[1:], "Incomplete reference"),
            (lambda data: pd.concat([data, data.iloc[:1]]), "Duplicate reference"),
            (lambda data: data.assign(sample_id="wrong"), "Photo identities"),
            (lambda data: data.assign(seed=data.seed + 1), "seeds differ"),
            (lambda data: data.assign(distance_generated_real_image=float("nan")), "incomplete"),
            (lambda data: data.assign(distance_generated_real_image=2.1), "Invalid cosine"),
        ]
        for mutate, error in mutations:
            with self.subTest(error=error), tempfile.TemporaryDirectory() as tmp:
                fixture = ComparisonFixture(Path(tmp))
                fixture.update_blip_csv(mutate)
                with self.assertRaisesRegex(ValueError, error):
                    fixture.run(dry_run=True)
                self.assertFalse(fixture.output.exists())

    def test_protocol_reference_features_and_generation_settings_must_match(self):
        for change in ("protocol", "reference", "generation", "manifest"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                fixture = ComparisonFixture(Path(tmp))
                path = fixture.blip / "run_config.json"
                config = json.loads(path.read_text())
                error = "protocols differ"
                if change == "protocol":
                    config["protocol"]["checkpoint_sha256"] = "different model"
                elif change == "reference":
                    archive = fixture.blip / "embeddings/real_images.npz"
                    with np.load(archive) as saved:
                        values = {key: saved[key] for key in saved.files}
                    values["embeddings"][0] *= -1
                    np.savez(archive, **values)
                    error = "same real-photo embeddings"
                else:
                    run = Path(config["runs"][0]["directory"]) / "run_config.json"
                    generation = json.loads(run.read_text())
                    generation["guidance_scale"] = 99
                    run.write_text(json.dumps(generation))
                    if change == "generation":
                        config["runs"][0]["run_config_sha256"] = sha256_file(run)
                        error = "Generation settings differ"
                    else:
                        error = "generation settings changed"
                path.write_text(json.dumps(config))
                with self.assertRaisesRegex(ValueError, error):
                    fixture.run(dry_run=True)


if __name__ == "__main__":
    unittest.main()
