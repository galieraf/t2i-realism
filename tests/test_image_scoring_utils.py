"""Metadata/pairing/cache tests only: no notebook execution or model downloads."""
import csv
import json
import math
import statistics
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from image_scoring_utils import REQUIRED, load_metadata, save_reports, score_dataset


class ScoringPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.generated = self.root / "data/generated"
        for generator in ["a", "b"]:
            folder = self.generated / generator
            (folder / "images").mkdir(parents=True)
            rows = []
            for base in [0, 1]:
                for seed in [1000 + base, 2000 + base]:
                    for modifier in ["none", "lighting"]:
                        prompt_id = base * 2 + (modifier != "none")
                        image = f"images/p{prompt_id}_s{seed}.png"
                        (folder / image).write_bytes(b"fixture")
                        rows.append(dict(image_path=image, prompt_id=prompt_id, seed=seed,
                                         split="train" if base == 0 else "test",
                                         base_prompt_id=base, modifier_name=modifier,
                                         modifier_text="light" if modifier != "none" else "",
                                         base_prompt=f"scene {base}",
                                         prompt=f"scene {base}" + (", light" if modifier != "none" else ""),
                                         model=generator))
            with (folder / "metadata.csv").open("w") as stream:
                writer = csv.DictWriter(stream, fieldnames=REQUIRED)
                writer.writeheader()
                writer.writerows(rows)

    def load(self, **kwargs):
        return load_metadata(self.root, self.generated, **kwargs)

    def test_limit_keeps_all_generators_seeds_and_variants(self):
        data = self.load(max_base_prompts=1)
        self.assertEqual(len(data), 8)
        self.assertEqual(set(data.generator), {"a", "b"})
        self.assertEqual(set(data.seed), {1000, 2000})
        self.assertEqual(set(data.modifier_name), {"none", "lighting"})

    def test_means_pool_splits_and_deltas_match_seeds_and_generators(self):
        data = self.load()
        data["quality"] = data.seed + data.generator.map({"a": 0, "b": 5000})
        data.loc[data.has_modifier, "quality"] += data.loc[data.has_modifier, "generator"].map(
            {"a": 3, "b": -2})
        out = self.root / "report"
        means, deltas = save_reports(data, ["quality"], ["quality"], out)
        self.assertEqual(len(means), 4)
        self.assertEqual(len(deltas), 2)
        self.assertEqual(deltas.set_index("generator").mean_delta.to_dict(), {"a": 3, "b": -2})
        baseline_means = means.loc[means.modifier_name.eq("none")].set_index("generator").mean_score
        self.assertEqual(baseline_means.to_dict(), {"a": 1500.5, "b": 6500.5})
        self.assertEqual(set(means.columns), {"generator", "model", "modifier_name", "metric",
                                             "count", "mean_score", "median_score", "std_score",
                                             "min_score", "max_score"})
        self.assertEqual(set(deltas.columns), {"generator", "model", "modifier_name", "metric",
                                              "pair_count", "mean_delta", "median_delta", "std_delta",
                                              "win_rate", "tie_rate"})
        self.assertTrue(means["count"].eq(4).all())
        self.assertTrue(deltas.pair_count.eq(4).all())
        self.assertEqual({p.name for p in out.iterdir()},
                         {"per_image_scores.csv", "mean_scores.csv", "mean_deltas.csv"})

        # Compact saved scores alone suffice to rebuild all reports, without a model.
        saved = pd.read_csv(out / "per_image_scores.csv", keep_default_na=False)
        self.assertNotIn("split", saved.columns)
        self.assertNotIn("sample_key", saved.columns)
        rebuilt_means, rebuilt_deltas = save_reports(saved, ["quality"], ["quality"], out)
        pd.testing.assert_frame_equal(means, rebuilt_means)
        pd.testing.assert_frame_equal(deltas, rebuilt_deltas)

    def test_median_spread_win_and_tie_rates_with_outlier(self):
        data = self.load(generators=["a"])
        data["quality"] = 5.0
        differences = [-1, -1, 0, 10]
        data.loc[data.has_modifier, "quality"] = [5 + x for x in differences]
        means, deltas = save_reports(data, ["quality"], ["quality"], self.root / "report")
        delta = deltas.iloc[0]
        self.assertEqual(delta.pair_count, 4)
        self.assertEqual(delta.mean_delta, 2.0)
        self.assertEqual(delta.median_delta, -0.5)
        self.assertAlmostEqual(delta.std_delta, statistics.stdev(differences))
        self.assertEqual(delta.win_rate, 0.25)
        self.assertEqual(delta.tie_rate, 0.25)
        modified = means.loc[means.modifier_name.eq("lighting")].iloc[0]
        self.assertEqual(modified.mean_score, 7.0)
        self.assertEqual(modified.median_score, 4.5)
        self.assertEqual(modified.min_score, 4.0)
        self.assertEqual(modified.max_score, 15.0)
        self.assertAlmostEqual(modified.std_score, statistics.stdev(differences))

    def test_single_pair_has_undefined_sample_standard_deviation(self):
        data = self.load(generators=["a"], max_base_prompts=1)
        data = data.loc[data.seed.eq(1000)].copy()
        data["quality"] = 1 + data.has_modifier.astype(int)
        means, deltas = save_reports(data, ["quality"], ["quality"], self.root / "report")
        self.assertTrue(means.std_score.isna().all())
        self.assertTrue(math.isnan(deltas.iloc[0].std_delta))
        self.assertEqual(deltas.iloc[0].win_rate, 1.0)

    def test_difference_uses_only_matching_baselines(self):
        data = self.load()
        data["quality"] = data.seed + data.has_modifier.astype(int) * 7
        # Keep all baselines but only one seed's modified image per base prompt.
        data = data.loc[~data.has_modifier | data.seed.lt(2000)]
        _, deltas = save_reports(data, ["quality"], ["quality"], self.root / "report")
        self.assertTrue(deltas.mean_delta.eq(7).all())

    def test_hps_reports_only_full_prompt_even_from_legacy_scores(self):
        data = self.load()
        data["hps_full_prompt"] = 10 + data.has_modifier.astype(int) * 4
        data["hps_base_prompt"] = 20 - data.has_modifier.astype(int)
        means, deltas = save_reports(data, ["hps_full_prompt"],
                                    ["hps_full_prompt"], self.root / "report")
        self.assertEqual(set(means.metric), {"hps_full_prompt"})
        self.assertEqual(set(deltas.metric), {"hps_full_prompt"})
        self.assertTrue(deltas.mean_delta.eq(4).all())
        self.assertTrue(deltas.win_rate.eq(1).all())
        exported = pd.read_csv(self.root / "report/per_image_scores.csv")
        self.assertNotIn("hps_base_prompt", exported.columns)

    def test_notebook_base_pass_reuses_baselines_and_resumes_both_metrics(self):
        notebook = json.loads((Path(__file__).resolve().parents[1] /
                               "notebooks/evaluation/evaluate_hpsv3.ipynb").read_text())
        source = "".join(notebook["cells"][5]["source"])
        calls = []

        def reward_mu(batch, prompt_column):
            calls.append((prompt_column, batch.modifier_name.tolist()))
            return [10 + (4 if prompt_column == "prompt" else -2) * int(modified)
                    for modified in batch.has_modifier]

        namespace = {"reward_mu": reward_mu}
        exec(source[source.index("def score_batch(batch):"):], namespace)
        data = self.load(max_base_prompts=1)
        out = self.root / "hps"
        config = {"scorer": "hpsv3", "text_protocols": ["prompt"]}
        full = score_dataset(data, namespace["score_batch"], ["hps_full_prompt"],
                             out, config, export_scores=False)
        base_config = {**config, "text_protocols": ["base_prompt"]}
        scored = score_dataset(full, namespace["score_base_batch"], ["hps_base_prompt"],
                               out / "base_prompt_cache", base_config, export_scores=False)
        self.assertEqual(calls[1], ("base_prompt", ["lighting"] * 4))
        self.assertTrue(scored.loc[~scored.has_modifier, "hps_base_prompt"].eq(10).all())
        columns = ["hps_full_prompt", "hps_base_prompt"]
        _, deltas = save_reports(scored, columns, columns, out)
        self.assertEqual(deltas.groupby("metric").mean_delta.first().to_dict(),
                         {"hps_full_prompt": 4, "hps_base_prompt": -2})
        saved = pd.read_csv(out / "per_image_scores.csv")
        self.assertTrue(set(columns).issubset(saved.columns))
        full = score_dataset(data, namespace["score_batch"], ["hps_full_prompt"],
                             out, config, export_scores=False)
        resumed = score_dataset(full, namespace["score_base_batch"], ["hps_base_prompt"],
                                out / "base_prompt_cache", base_config, export_scores=False)
        self.assertEqual(len(calls), 2)
        pd.testing.assert_frame_equal(scored, resumed)

    def test_hps_drops_base_pass_and_resumes_full_scores_without_rescoring(self):
        data = self.load(max_base_prompts=1)
        out = self.root / "hps"
        old_columns = ["hps_full_prompt", "hps_base_prompt"]
        old_config = {"scorer": "hpsv3", "text_protocols": ["prompt", "base_prompt"],
                      "checkpoint_sha256": "original-weights"}
        score_dataset(data.iloc[:4], lambda batch: {c: [2.5] * len(batch) for c in old_columns},
                      old_columns, out, old_config)
        config = {**old_config, "text_protocols": ["prompt"]}
        calls = []

        def full_only(batch):
            calls.extend(batch.sample_key)
            return {"hps_full_prompt": [3.0] * len(batch)}

        with self.assertRaisesRegex(ValueError, "config changed"):
            score_dataset(data, full_only, ["hps_full_prompt"], out,
                          {**config, "checkpoint_sha256": "different-weights"})
        self.assertEqual(calls, [])
        resumed = score_dataset(data, full_only, ["hps_full_prompt"], out, config)
        self.assertEqual(calls, data.iloc[4:].sample_key.tolist())
        self.assertNotIn("hps_base_prompt", resumed.columns)
        self.assertTrue(resumed.iloc[:4].hps_full_prompt.eq(2.5).all())
        self.assertTrue(resumed.iloc[4:].hps_full_prompt.eq(3.0).all())
        saved = json.loads((out / "run_config.json").read_text())
        self.assertEqual(saved["score_columns"], ["hps_full_prompt"])
        self.assertEqual(saved["text_protocols"], ["prompt"])
        score_dataset(data, full_only, ["hps_full_prompt"], out, config)
        self.assertEqual(len(calls), len(data) - 4)
        with self.assertRaisesRegex(ValueError, "config changed"):
            score_dataset(data, full_only, old_columns, out, old_config)

    def test_hps_legacy_report_choice_does_not_invalidate_cached_scores(self):
        data = self.load(max_base_prompts=1)
        out = self.root / "hps"
        columns = ["hps_full_prompt", "hps_base_prompt"]
        config = {"scorer": "hpsv3", "text_protocols": ["prompt", "base_prompt"]}
        first = score_dataset(data, lambda batch: {c: [2.5] * len(batch) for c in columns},
                              columns, out, config)
        path = out / "run_config.json"
        legacy = json.loads(path.read_text())
        legacy["paired_protocol"] = "base_prompt"
        path.write_text(json.dumps(legacy))

        def must_not_score(batch):
            self.fail("Changing report protocols must not rerun inference")

        resumed = score_dataset(data, must_not_score, columns, out, config)
        pd.testing.assert_frame_equal(first, resumed)
        self.assertNotIn("paired_protocol", json.loads(path.read_text()))
        with self.assertRaisesRegex(ValueError, "config changed"):
            score_dataset(data, must_not_score, columns, out,
                          {**config, "text_protocols": ["different"]})

    def test_report_rejects_missing_baselines_and_handles_baseline_only(self):
        data = self.load()
        data["quality"] = 1.0
        out = self.root / "report"
        with self.assertRaisesRegex(ValueError, "Missing baseline"):
            save_reports(data.loc[data.has_modifier], ["quality"], ["quality"], out)
        means, deltas = save_reports(data.loc[~data.has_modifier], ["quality"], ["quality"], out)
        self.assertEqual(len(means), 2)
        self.assertTrue(deltas.empty)

    def test_missing_baseline_duplicate_and_missing_file_rejected(self):
        path = self.generated / "a/metadata.csv"
        original = pd.read_csv(path, keep_default_na=False)
        original.iloc[1:].to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "no baseline"):
            self.load()
        pd.concat([original, original.iloc[:1]]).to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.load()
        original.to_csv(path, index=False)
        (path.parent / original.iloc[0].image_path).unlink()
        with self.assertRaises(FileNotFoundError):
            self.load()

    def test_resume_recovers_partial_tail_and_rejects_config_change(self):
        data = self.load(max_base_prompts=1)
        out = self.root / "scores"
        calls = []
        def scorer(batch):
            calls.extend(batch.sample_key)
            return {"score": [2.5] * len(batch)}
        first = score_dataset(data, scorer, ["score"], out, {"model": "test"}, 3)
        self.assertEqual(len(calls), 8)
        with (out / "scores.jsonl").open("a") as stream:
            stream.write('{"sample_key":')
        second = score_dataset(data, scorer, ["score"], out, {"model": "test"}, 2)
        self.assertEqual(len(calls), 8)
        pd.testing.assert_frame_equal(first, second)
        with self.assertRaisesRegex(ValueError, "config changed"):
            score_dataset(data, scorer, ["score"], out, {"model": "different"})
        Path(data.iloc[0].resolved_image_path).write_bytes(b"changed image")
        changed = self.load(max_base_prompts=1)
        score_dataset(changed, scorer, ["score"], out, {"model": "test"}, 2)
        self.assertEqual(len(calls), 9)

    def test_nonfinite_results_not_cached(self):
        data = self.load(max_base_prompts=1)
        out = self.root / "scores"
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            score_dataset(data, lambda batch: {"score": [float("nan")] * len(batch)},
                          ["score"], out, {"model": "test"})
        self.assertEqual((out / "scores.jsonl").read_text(), "")


if __name__ == "__main__":
    unittest.main()
