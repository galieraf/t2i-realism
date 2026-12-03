"""Verify selection isolation, resumable generation, and FID inputs without weights."""
from contextlib import redirect_stdout
import io
import json
import re
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import scipy.linalg
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/laion_face"))
import laion_face_experiment as common
import prepare_laion_face_experiment as preparation
import generate_laion_face as generation
import evaluate_laion_face_fid as evaluation


class Fixture:
    def __init__(self, root):
        self.root = root
        self.source = root / "source"
        (self.source / "images").mkdir(parents=True)
        self.link = root / "dataset_link"
        self.link.symlink_to(self.source, target_is_directory=True)
        self.db = root / "reviews.sqlite3"
        self.output = root / "experiment"
        self.rows = []
        for index, (sid, base_id) in enumerate(zip(("z", "b", "x", "a", "c"), (20, 5, 42, 9, 17))):
            image = self.source / f"images/{sid}.png"
            Image.new("RGB", (64, 80), (index * 30, 10, 20)).save(image)
            self.rows.append(dict(sample_id=sid, base_prompt_id=base_id,
                                  caption=f"  Photograph {index}, a café portrait  ", image_path=f"images/{sid}.png",
                                  sha256=common.sha256_file(image), width=64, height=80, faces="[]"))
        (self.source / "metadata.csv").write_bytes(common.csv_bytes(self.rows))
        with sqlite3.connect(self.db) as db:
            db.execute("CREATE TABLE reviews (dataset TEXT, sample_id TEXT, decision TEXT, note TEXT, "
                       "tags TEXT, revision INTEGER, updated_at TEXT)")
            # Insertion, alphabetic, and source metadata orders deliberately differ.
            for sid in ("a", "x", "z", "c"):
                db.execute("INSERT INTO reviews VALUES (?,?,?,?,?,?,?)",
                           (str(self.source.resolve()), sid, "keep", "checked", '["tag"]', 1, "2026-10-16"))
            db.execute("INSERT INTO reviews VALUES (?,?,?,?,?,?,?)",
                       (str(root / "other"), "b", "keep", "", "[]", 1, "2026-10-16"))

    def prepare(self, *extra):
        args = preparation.parse_args([
            "--dataset", str(self.link), "--review-db", str(self.db), "--output-dir", str(self.output),
            "--count", "3", *extra])
        with redirect_stdout(io.StringIO()):
            preparation.prepare(args)
        return args

    def generate_args(self, generator="SD1.4", *extra):
        return generation.parse_args([
            "--generator", generator, "--experiment-dir", str(self.output),
            "--output-dir", str(self.root / generator), "--width", "64", "--height", "64", *extra])


class FakeGenerator:
    def __init__(self, device):
        self.device = device

    def manual_seed(self, seed):
        self.seed = seed
        return self


class FakePipelines:
    def __init__(self):
        self.calls = []
        self.pipe = Mock(side_effect=self.generate)
        self.pipe.to.return_value = self.pipe
        self.factory = Mock()
        self.factory.from_pretrained.return_value = self.pipe
        self.modules = {
            "torch": SimpleNamespace(Generator=FakeGenerator, float16="fp16", bfloat16="bf16",
                                     cuda=SimpleNamespace(synchronize=Mock())),
            "diffusers": SimpleNamespace(StableDiffusionPipeline=self.factory, StableDiffusion3Pipeline=self.factory,
                                         Flux2KleinPipeline=self.factory),
        }

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(images=[Image.new("RGB", (kwargs["width"], kwargs["height"]), (80, 40, 10))
                                       for _ in kwargs["prompt"]])

    @staticmethod
    def audit(prompts, generator, model, output):
        (output / "token_lengths.csv").write_text("fixture\n")
        common.atomic_json(output / "token_summary.json", {
            "schema_version": 2, "run_config_sha256": common.sha256_file(output / "run_config.json")})

    def run(self, args):
        with patch.dict(sys.modules, self.modules), patch.object(generation, "token_audit", side_effect=self.audit):
            with redirect_stdout(io.StringIO()):
                generation.generate(args)


class SelectionTests(unittest.TestCase):
    def test_first_keep_source_order_exact_captions_and_no_image_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture(Path(tmp))
            source_before = common.sha256_file(fixture.source / "metadata.csv")
            db_before = common.sha256_file(fixture.db)
            fixture.prepare()
            selection, rows, prompts = common.load_experiment(fixture.output)
            self.assertEqual([r["sample_id"] for r in rows], ["z", "x", "a"])
            self.assertEqual([int(r["base_prompt_id"]) for r in rows], [20, 42, 9])
            self.assertEqual(selection["n_kept"], 4)
            self.assertEqual(len((fixture.output / "kept_pool.jsonl").read_text().splitlines()), 4)
            self.assertEqual(len(prompts), 21)
            self.assertEqual(prompts[0]["prompt"], fixture.rows[0]["caption"])
            self.assertEqual(prompts[1]["prompt"], fixture.rows[0]["caption"] + ", highly detailed, high quality, high resolution")
            self.assertEqual(prompts[0]["sample_id"], "z")
            self.assertEqual(common.reference_image(Path(selection["source_dataset"]), rows[0]),
                             fixture.source / "images/z.png")
            self.assertFalse((fixture.output / "images").exists())
            self.assertFalse(any(p.is_symlink() for p in fixture.output.rglob("*")))
            self.assertEqual(source_before, common.sha256_file(fixture.source / "metadata.csv"))
            self.assertEqual(db_before, common.sha256_file(fixture.db))

    def test_dry_run_and_frozen_snapshot_after_review_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture(Path(tmp))
            fixture.prepare("--dry-run")
            self.assertFalse(fixture.output.exists())
            fixture.prepare()
            before = common.sha256_file(fixture.output / "selection.json")
            with sqlite3.connect(fixture.db) as db:
                db.execute("UPDATE reviews SET decision='exclude'")
            fixture.prepare()
            self.assertEqual(before, common.sha256_file(fixture.output / "selection.json"))
            with self.assertRaisesRegex(ValueError, "different settings"):
                fixture.prepare("--count", "2")

    def test_insufficient_keep_changed_photo_and_changed_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture(Path(tmp))
            with self.assertRaisesRegex(ValueError, "found 4"):
                fixture.prepare("--count", "5")
            fixture.prepare()
            image = fixture.source / "images/z.png"
            saved = image.read_bytes()
            image.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Reference image changed"):
                common.load_experiment(fixture.output)
            image.write_bytes(saved)
            with (fixture.output / "prompts/prompts_v2.json").open("a") as file:
                file.write(" ")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                common.load_experiment(fixture.output)


class GenerationTests(unittest.TestCase):
    def test_dry_run_writes_nothing_for_all_generators(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture(Path(tmp))
            fixture.prepare()
            for model in common.MODELS:
                with self.subTest(model=model), patch.object(generation, "token_audit") as audit:
                    with redirect_stdout(io.StringIO()):
                        generation.generate(fixture.generate_args(model, "--dry-run"))
                    audit.assert_not_called()
                    self.assertFalse((fixture.root / model).exists())

    def test_smoke_then_full_resume_same_seeds_and_fid_validation(self):
        for model in common.MODELS:
            with self.subTest(model=model), tempfile.TemporaryDirectory() as tmp:
                fixture = Fixture(Path(tmp))
                fixture.prepare()
                harness = FakePipelines()
                harness.run(fixture.generate_args(model, "--max-base-prompts", "1"))
                output = fixture.root / model
                self.assertEqual(len(common.read_csv(output / "metadata.csv")), 7)
                self.assertEqual([g.seed for c in harness.calls for g in c["generator"]], [1020] * 7)
                self.assertFalse(json.loads((output / "generation_status.json").read_text())["complete"])
                harness.calls.clear()
                harness.run(fixture.generate_args(model))
                self.assertEqual(sum(len(c["prompt"]) for c in harness.calls), 14)
                refs, groups = evaluation.validate_groups(fixture.output, output, 1000)
                self.assertEqual(len(refs), 3)
                self.assertEqual(len(groups), 7)
                self.assertTrue(json.loads((output / "generation_status.json").read_text())["complete"])
                harness.calls.clear()
                harness.run(fixture.generate_args(model))
                self.assertFalse(harness.calls)
                image = output / common.read_csv(output / "metadata.csv")[0]["image_path"]
                image.write_bytes(b"interrupted image")
                harness.run(fixture.generate_args(model))
                self.assertEqual(sum(len(c["prompt"]) for c in harness.calls), 1)

    def test_reject_changed_settings_and_mismatched_existing_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture(Path(tmp))
            fixture.prepare()
            harness = FakePipelines()
            harness.run(fixture.generate_args("SD1.4", "--max-base-prompts", "1"))
            for option, value in (("--num-inference-steps", "3"), ("--seed-offset", "42"),
                                  ("--guidance-scale", "1"), ("--batch-size", "1"), ("--width", "128")):
                with self.subTest(option=option), self.assertRaisesRegex(ValueError, "settings changed"):
                    harness.run(fixture.generate_args("SD1.4", option, value))
            metadata = fixture.root / "SD1.4/metadata.csv"
            rows = common.read_csv(metadata)
            rows[0]["prompt"] = "wrong caption"
            metadata.write_bytes(common.csv_bytes(rows))
            with self.assertRaisesRegex(ValueError, "prompt mismatch"):
                harness.run(fixture.generate_args())

    def test_token_audit_records_truncation_and_flux_chat_formatting(self):
        class Tokenizer:
            calls = []

            def __call__(self, texts, **kwargs):
                ids, offsets = [], []
                for text in texts:
                    spans = [(match.start(), match.end()) for match in re.finditer(r"\S+", text)]
                    if kwargs.get("truncation"):
                        spans = spans[:kwargs["max_length"] - 2]
                    ids.append(list(range(len(spans) + 2)))
                    offsets.append([(0, 0), *spans, (0, 0)])
                return {"input_ids": ids, "offset_mapping": offsets}

            def apply_chat_template(self, messages, **kwargs):
                self.calls.append(kwargs)
                return "chat prefix " + messages[0]["content"]

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            common.atomic_json(output / "run_config.json", {})
            factory = Mock()
            factory.from_pretrained.return_value = Tokenizer()
            prompts = [dict(prompt_id=0, sample_id="z", modifier_name="none", prompt="word " * 80)]
            with patch.dict(sys.modules, {"transformers": SimpleNamespace(
                    CLIPTokenizer=factory, T5TokenizerFast=factory, Qwen2TokenizerFast=factory)}):
                with redirect_stdout(io.StringIO()):
                    generation.token_audit(prompts, "SD1.4", "fixture", output)
                    self.assertEqual(common.read_csv(output / "token_lengths.csv")[0]["truncated"], "True")
                    generation.token_audit(prompts, "FLUX.2_klein_9B", "fixture", output)
                    self.assertEqual(common.read_csv(output / "token_lengths.csv")[0]["token_count"], "84")
                    self.assertFalse(Tokenizer.calls[0]["enable_thinking"])

    def test_token_audit_distinguishes_full_partial_and_missing_modifiers(self):
        class Tokenizer:
            def __call__(self, texts, **kwargs):
                ids, offsets = [], []
                for text in texts:
                    spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
                    if kwargs.get("truncation"):
                        spans = spans[:kwargs["max_length"] - 2]
                    ids.append(list(range(len(spans) + 2)))
                    offsets.append([(0, 0), *spans, (0, 0)])
                return {"input_ids": ids, "offset_mapping": offsets}

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            common.atomic_json(output / "run_config.json", {})
            prompts = []
            for pid, length in enumerate((72, 74, 75)):
                base = " ".join(["base"] * length)
                prompts.append(dict(prompt_id=pid, sample_id=str(pid), modifier_name="lighting",
                                    base_prompt=base, prompt=base + ", one two three"))
            factory = Mock()
            factory.from_pretrained.return_value = Tokenizer()
            with patch.dict(sys.modules, {"transformers": SimpleNamespace(CLIPTokenizer=factory)}):
                with redirect_stdout(io.StringIO()):
                    generation.token_audit(prompts, "SD1.4", "fixture", output)
            rows = common.read_csv(output / "token_lengths.csv")
            self.assertEqual([r["modifier_status"] for r in rows], ["full", "partial", "missing"])
            self.assertEqual([int(r["modifier_tokens_kept"]) for r in rows], [3, 1, 0])


class EvaluationTests(unittest.TestCase):
    def test_reject_partial_duplicate_wrong_size_seed_and_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture(Path(tmp))
            fixture.prepare()
            FakePipelines().run(fixture.generate_args())
            output = fixture.root / "SD1.4"
            metadata = output / "metadata.csv"
            rows = common.read_csv(metadata)
            for changed, message in ((rows[:-1], "Incomplete group"), (rows + [rows[0]], "Duplicate"),
                                     ([dict(rows[0], seed=0)] + rows[1:], "mismatch")):
                metadata.write_bytes(common.csv_bytes(changed))
                with self.assertRaisesRegex(ValueError, message):
                    evaluation.validate_groups(fixture.output, output, 1000)
            metadata.write_bytes(common.csv_bytes(rows))
            image = output / rows[0]["image_path"]
            Image.new("RGB", (128, 64)).save(image)
            with self.assertRaisesRegex(ValueError, "dimensions"):
                evaluation.validate_groups(fixture.output, output, 1000)

    def test_frechet_distance_known_gaussians(self):
        zero, identity = np.zeros(3), np.eye(3)
        self.assertAlmostEqual(evaluation.frechet_distance(zero, identity, zero, identity), 0)
        self.assertAlmostEqual(evaluation.frechet_distance(zero, identity, np.ones(3), identity), 3)
        self.assertAlmostEqual(evaluation.frechet_distance(zero, identity, zero, identity * 4), 3)

    def test_content_keyed_feature_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            extractor = Mock(return_value=np.ones((2, 3)))
            for _ in range(2):
                features = evaluation.cached_features(["one", "two"], ["a", "b"], {"mode": "clean"},
                                                      Path(tmp), extractor)
                np.testing.assert_array_equal(features, np.ones((2, 3)))
            self.assertEqual(extractor.call_count, 1)
            evaluation.cached_features(["one", "two"], ["a", "changed"], {"mode": "clean"}, Path(tmp), extractor)
            self.assertEqual(extractor.call_count, 2)

    def test_end_to_end_metric_reports_and_cache_resume_without_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture(Path(tmp))
            fixture.prepare()
            FakePipelines().run(fixture.generate_args())
            extracted = []

            def extract(paths, **kwargs):
                extracted.append(paths)
                # Distinct, deterministic features, without Inception weights.
                return np.asarray([[i + 1.0, float(i * i + len(Path(path).stem))] for i, path in enumerate(paths)])

            fid = SimpleNamespace(get_files_features=extract, kernel_distance=lambda *a, **kw: 0.125)
            args = evaluation.parse_args([
                "--reference-dir", str(fixture.output), "--generated-dir", str(fixture.root / "SD1.4"),
                "--output-dir", str(fixture.root / "scores"), "--device", "cpu"])
            modules = {"torch": SimpleNamespace(device=lambda value: value),
                       "cleanfid": SimpleNamespace(fid=fid),
                       "cleanfid.features": SimpleNamespace(build_feature_extractor=Mock(return_value="extractor"))}
            with patch.dict(sys.modules, modules), patch.object(evaluation.importlib.metadata, "version", return_value="test"):
                with redirect_stdout(io.StringIO()):
                    evaluation.evaluate(args)
                    count = len(extracted)
                    self.assertGreater(count, 1)
                    evaluation.evaluate(args)
                    self.assertEqual(len(extracted), count)
                    args.kid_seed = 43
                    with self.assertRaisesRegex(ValueError, "FID settings/images changed"):
                        evaluation.evaluate(args)
            scores = common.read_csv(fixture.root / "scores/scores.csv")
            self.assertEqual(len(scores), 7)
            baseline = next(row for row in scores if row["modifier_name"] == "none")
            self.assertEqual(float(baseline["delta_fid"]), 0)
            self.assertEqual(float(baseline["delta_kid"]), 0)
            self.assertTrue(all(row["n_real"] == row["n_generated"] == "3" for row in scores))
            self.assertTrue(all(Path(path).is_relative_to(fixture.source) for path in extracted[0]))


if __name__ == "__main__":
    unittest.main()
