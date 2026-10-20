"""Check native/legacy safety flags and paired FID exclusions without model weights."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from test_laion_face_experiment import Fixture, FakePipelines
import laion_face_experiment as common
import generate_laion_face as generation
import evaluate_laion_face_fid as evaluation
import safety_tracking as safety


class FlaggedPipelines(FakePipelines):
    def generate(self, **kwargs):
        result = super().generate(**kwargs)
        flags = []
        for index, (prompt, generator) in enumerate(zip(kwargs["prompt"], kwargs["generator"])):
            blocked = generator.seed == 1020 and (
                prompt.endswith("IMG_4827.JPG") or prompt.endswith("imperfect exposure"))
            flags.append(blocked)
            if blocked:
                result.images[index] = Image.new("RGB", (kwargs["width"], kwargs["height"]))
        result.nsfw_content_detected = flags
        return result


class SafetyTests(unittest.TestCase):
    def test_disabled_checker_load_options_flags_resume_and_fid_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture(Path(tmp))
            fixture.prepare()
            harness = FakePipelines()
            args = fixture.generate_args("SD1.4", "--disable-safety-checker", "--max-base-prompts", "1")
            harness.run(args)
            options = harness.factory.from_pretrained.call_args.kwargs
            self.assertIsNone(options["safety_checker"])
            self.assertIs(options["requires_safety_checker"], False)
            output = fixture.root / "SD1.4"
            config = json.loads((output / "run_config.json").read_text())
            self.assertEqual(config["safety_checker"], "disabled")
            harness.calls.clear()
            harness.run(fixture.generate_args("SD1.4", "--disable-safety-checker"))
            self.assertEqual(sum(len(c["prompt"]) for c in harness.calls), 14)
            self.assertEqual([g.seed for c in harness.calls for g in c["generator"]], [1042] * 7 + [1009] * 7)
            records = list(safety.load_events(output).values())
            self.assertEqual(len(records), 21)
            self.assertEqual({r["status"] for r in records}, {"disabled"})
            self.assertTrue(all(r["nsfw_detected"] is None for r in records))
            summary = json.loads((output / "safety_summary.json").read_text())
            self.assertEqual(summary["n_safety_checker_disabled"], 21)
            self.assertEqual(summary["n_pipeline_checked"], 0)
            self.assertEqual(summary["n_no_pipeline_flag"], 21)
            self.assertIsNone(summary["pipeline_block_fraction"])
            refs, groups = evaluation.validate_groups(fixture.output, output, 1000)
            retained, filtered, excluded = safety.filter_blocked_groups(refs, groups, records)
            self.assertEqual(len(retained), 3)
            self.assertTrue(all(len(images) == 3 for images in filtered.values()))
            self.assertFalse(excluded)
            harness.calls.clear()
            harness.run(fixture.generate_args("SD1.4", "--disable-safety-checker"))
            self.assertFalse(harness.calls)
            with self.assertRaisesRegex(ValueError, "settings changed"):
                harness.run(fixture.generate_args())

    def test_cannot_disable_checker_in_existing_checked_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture(Path(tmp))
            fixture.prepare()
            harness = FlaggedPipelines()
            harness.run(fixture.generate_args())
            output = fixture.root / "SD1.4"
            before = {p.relative_to(output): p.read_bytes() for p in output.rglob("*") if p.is_file()}
            with self.assertRaisesRegex(ValueError, "settings changed"):
                harness.run(fixture.generate_args("SD1.4", "--disable-safety-checker"))
            self.assertEqual(before, {p.relative_to(output): p.read_bytes() for p in output.rglob("*") if p.is_file()})

    def test_existing_native_checked_run_migrates_as_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture(Path(tmp))
            fixture.prepare()
            harness = FlaggedPipelines()
            harness.run(fixture.generate_args())
            output = fixture.root / "SD1.4"
            config = json.loads((output / "run_config.json").read_text())
            config.pop("safety_checker")
            config["generator_script_sha256"] = generation.SD14_CHECKED_ENGINE_HASH
            common.atomic_json(output / "run_config.json", config)
            original = {p.name: p.read_bytes() for p in (output / "images").glob("*.png")}
            with self.assertRaisesRegex(ValueError, "settings changed"):
                harness.run(fixture.generate_args("SD1.4", "--disable-safety-checker"))
            harness.calls.clear()
            harness.run(fixture.generate_args("SD1.4", "--reports-only"))
            self.assertFalse(harness.calls)
            migrated = json.loads((output / "run_config.json").read_text())
            self.assertEqual(migrated["safety_checker"], "enabled")
            self.assertEqual(migrated["previous_generator_script_sha256"], generation.SD14_CHECKED_ENGINE_HASH)
            self.assertEqual(original, {p.name: p.read_bytes() for p in (output / "images").glob("*.png")})

    def test_native_flags_summary_and_whole_group_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture(Path(tmp))
            fixture.prepare()
            harness = FlaggedPipelines()
            harness.run(fixture.generate_args())
            output = fixture.root / "SD1.4"
            summary = json.loads((output / "safety_summary.json").read_text())
            self.assertEqual(summary["n_pipeline_checked"], 21)
            self.assertEqual(summary["n_pipeline_blocked"], 2)
            self.assertEqual(summary["n_legacy_black"], 0)
            self.assertAlmostEqual(summary["pipeline_block_fraction"], 2 / 21)
            self.assertEqual(summary["excluded_base_prompt_ids"], [20])
            self.assertEqual(summary["by_category"]["filename_cue"]["n_pipeline_blocked"], 1)
            self.assertEqual(summary["by_category"]["none"]["n_pipeline_blocked"], 0)
            refs, groups = evaluation.validate_groups(fixture.output, output, 1000)
            records = safety.safety_snapshot(output, common.read_csv(output / "metadata.csv"))
            retained, filtered, excluded = safety.filter_blocked_groups(refs, groups, records)
            self.assertEqual(set(retained), {42, 9})
            self.assertTrue(all(set(images) == {42, 9} for images in filtered.values()))
            self.assertEqual(excluded[0]["blocked_categories"], ["filename_cue", "photographic_imperfections"])
            baseline_blocked = [dict(record, nsfw_detected=True, status="blocked")
                                if int(record["base_prompt_id"]) == 42 and record["modifier_name"] == "none"
                                else record for record in records]
            remaining, _, _ = safety.filter_blocked_groups(refs, groups, baseline_blocked)
            self.assertEqual(set(remaining), {9})
            self.assertEqual(len(list((output / "images").glob("*.png"))), 21)
            before = (output / "safety_events.jsonl").read_bytes()
            harness.run(fixture.generate_args())
            self.assertEqual(before, (output / "safety_events.jsonl").read_bytes())

    def test_no_pipeline_flag_is_not_a_negative_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture(Path(tmp))
            fixture.prepare()
            FakePipelines().run(fixture.generate_args("SD3.5"))
            output = fixture.root / "SD3.5"
            summary = json.loads((output / "safety_summary.json").read_text())
            self.assertEqual(summary["n_pipeline_checked"], 0)
            self.assertEqual(summary["n_no_pipeline_flag"], 21)
            self.assertIsNone(summary["pipeline_block_fraction"])
            self.assertTrue(all(record["nsfw_detected"] is None for record in safety.load_events(output).values()))

    def test_legacy_reports_migrate_known_engine_without_regeneration(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture(Path(tmp))
            fixture.prepare()
            harness = FlaggedPipelines()
            harness.run(fixture.generate_args())
            output = fixture.root / "SD1.4"
            (output / "safety_events.jsonl").unlink()
            original_images = {p.name: p.read_bytes() for p in (output / "images").glob("*.png")}
            metadata_bytes = (output / "metadata.csv").read_bytes()
            config = json.loads((output / "run_config.json").read_text())
            config["generator_script_sha256"] = generation.LEGACY_ENGINE_HASHES["SD1.4"]
            common.atomic_json(output / "run_config.json", config)
            harness.calls.clear()
            harness.run(fixture.generate_args("SD1.4", "--reports-only"))
            self.assertFalse(harness.calls)
            self.assertEqual(metadata_bytes, (output / "metadata.csv").read_bytes())
            for name, contents in original_images.items():
                self.assertEqual(contents, (output / "images" / name).read_bytes())
            migrated = json.loads((output / "run_config.json").read_text())
            self.assertEqual(migrated["previous_generator_script_sha256"], generation.LEGACY_ENGINE_HASHES["SD1.4"])
            summary = json.loads((output / "safety_summary.json").read_text())
            self.assertEqual(summary["n_legacy_black"], 2)
            self.assertEqual(summary["n_legacy_unrecorded"], 19)
            self.assertEqual(summary["n_pipeline_blocked"], 0)
            self.assertIsNone(summary["pipeline_block_fraction"])

    def test_interrupted_run_keeps_observed_flags_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture(Path(tmp))
            fixture.prepare()
            harness = FlaggedPipelines()
            original = harness.generate
            calls = 0

            def interrupted(**kwargs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError("simulated timeout")
                return original(**kwargs)

            harness.pipe.side_effect = interrupted
            with self.assertRaisesRegex(RuntimeError, "simulated timeout"):
                harness.run(fixture.generate_args())
            output = fixture.root / "SD1.4"
            self.assertEqual(json.loads((output / "safety_summary.json").read_text())["n_images"], 2)
            harness.pipe.side_effect = original
            harness.run(fixture.generate_args())
            self.assertEqual(json.loads((output / "safety_summary.json").read_text())["n_images"], 21)

    def test_resume_recovers_flag_when_killed_between_image_save_and_flag_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture(Path(tmp))
            fixture.prepare()
            harness = FlaggedPipelines()
            with patch.object(safety.SafetyTracker, "record", side_effect=RuntimeError("lost flag write")):
                with self.assertRaisesRegex(RuntimeError, "lost flag write"):
                    harness.run(fixture.generate_args())
            output = fixture.root / "SD1.4"
            self.assertEqual(len(list((output / "images").glob("*.png"))), 1)
            harness.run(fixture.generate_args())
            summary = json.loads((output / "safety_summary.json").read_text())
            self.assertEqual(summary["n_pipeline_checked"], 21)
            self.assertEqual(summary["n_legacy_unrecorded"], 0)

    def test_partial_journal_tail_is_repaired_and_image_hashes_are_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture(Path(tmp))
            fixture.prepare()
            FlaggedPipelines().run(fixture.generate_args())
            output = fixture.root / "SD1.4"
            path = output / "safety_events.jsonl"
            before = path.read_bytes()
            path.write_bytes(before + b'{"prompt_id":')
            tracker = safety.SafetyTracker(output)
            self.assertEqual(path.read_bytes(), before)
            path.write_bytes(before.rstrip(b"\n"))
            safety.SafetyTracker(output)
            self.assertEqual(path.read_bytes(), before)
            rows = common.read_csv(output / "metadata.csv")
            Image.new("RGB", (64, 64), (123, 0, 0)).save(output / rows[0]["image_path"])
            with self.assertRaisesRegex(ValueError, "Image changed"):
                safety.safety_snapshot(output, rows, tracker.records)

    def test_fid_reports_use_same_filtered_ids_for_all_categories_and_real_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture(Path(tmp))
            fixture.prepare()
            FlaggedPipelines().run(fixture.generate_args())
            extracted = []

            def extract(paths, **kwargs):
                extracted.append(paths)
                return np.array([[float(i), float(i + 1)] for i in range(len(paths))])

            fid = SimpleNamespace(get_files_features=extract, kernel_distance=lambda *a, **kw: 0.1)
            modules = {"torch": SimpleNamespace(device=lambda value: value),
                       "cleanfid": SimpleNamespace(fid=fid),
                       "cleanfid.features": SimpleNamespace(build_feature_extractor=Mock(return_value="extractor"))}
            args = evaluation.parse_args([
                "--reference-dir", str(fixture.output), "--generated-dir", str(fixture.root / "SD1.4"),
                "--output-dir", str(fixture.root / "scores"), "--device", "cpu"])
            with patch.dict(sys.modules, modules), patch.object(evaluation.importlib.metadata, "version", return_value="test"):
                with redirect_stdout(io.StringIO()):
                    evaluation.evaluate(args)
            scores = common.read_csv(fixture.root / "scores/scores.csv")
            self.assertTrue(all(row["n_real"] == row["n_generated"] == "2" for row in scores))
            self.assertTrue(all(row["n_excluded_groups"] == "1" for row in scores))
            self.assertEqual({Path(path).stem for path in extracted[0]}, {"x", "a"})
            excluded = json.loads((fixture.root / "scores/excluded_groups.json").read_text())
            self.assertEqual([row["base_prompt_id"] for row in excluded], [20])

    def test_peer_blocks_exclude_same_group_from_an_unblocked_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture(Path(tmp))
            fixture.prepare()
            FlaggedPipelines().run(fixture.generate_args("SD1.4"))
            FakePipelines().run(fixture.generate_args("SD3.5"))
            args = evaluation.parse_args([
                "--reference-dir", str(fixture.output), "--generated-dir", str(fixture.root / "SD3.5"),
                "--output-dir", str(fixture.root / "scores"), "--safety-peer-dir", str(fixture.root / "SD1.4"),
                "--dry-run"])
            with redirect_stdout(io.StringIO()) as output:
                evaluation.evaluate(args)
            self.assertIn("excluded 1 whole caption groups", output.getvalue())
            self.assertIn("retained 2/3 references", output.getvalue())
            self.assertFalse((fixture.root / "scores").exists())


if __name__ == "__main__":
    unittest.main()
