"""BLIP workflow contracts, atomic resume and paired distances without model weights."""
from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/laion_face"))
import caption_laion_face_blip as captioning
import prepare_laion_face_blip_experiment as preparation
import laion_face_experiment as common
import evaluate_laion_face_clip_distances as clip_evaluation
import compare_laion_face_caption_experiments as comparison
from evaluate_laion_face_fid import validate_groups
from plot_laion_face_clip_distances import build_plots, validate_distances, X, Y, LEGACY_Y
from test_laion_face_experiment import Fixture, FakePipelines
from test_laion_face_clip_distances import fake_tokenize


class CaptionEncoder:
    seen = []

    def __init__(self, *args):
        pass

    def images(self, paths):
        self.seen.extend(paths)
        return [{"blip_caption": f"a portrait of person {p.stem}", "generated_token_count": 7,
                 "hit_token_limit": False} for p in paths]


class BlipTests(unittest.TestCase):
    def setUp(self):
        CaptionEncoder.seen = []
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.fixture = Fixture(self.root)
        self.fixture.prepare()
        self.captions = self.root / "captions"
        self.derived = self.root / "blip_experiment"
        self.resolver = Mock(return_value={"path": self.root, "resolved_revision": "a" * 40,
                                          "artifact_sha256": {"mock.bin": "b" * 64}})

    def args(self, *extra):
        return captioning.parse_args(["--reference-dir", str(self.fixture.output), "--output-dir",
                                      str(self.captions), "--device", "cpu", "--batch-size", "2", *extra])

    def caption(self, *extra, encoder=CaptionEncoder):
        with redirect_stdout(io.StringIO()):
            return captioning.caption(self.args(*extra), encoder_factory=encoder, snapshot_resolver=self.resolver)

    def prepare(self, *extra):
        args = preparation.parse_args(["--source-experiment", str(self.fixture.output), "--captions-dir",
                                       str(self.captions), "--output-dir", str(self.derived), *extra])
        with redirect_stdout(io.StringIO()):
            return preparation.prepare(args)

    def test_dry_run_has_no_writes_downloads_or_ml_imports(self):
        with patch.dict(sys.modules, {"torch": None, "transformers": None}):
            self.caption("--dry-run")
        self.assertFalse(self.captions.exists())
        self.resolver.assert_not_called()

    def test_native_caption_inference_has_no_text_prefix_and_audits_eos(self):
        image_path = self.root / "rgba.png"
        Image.new("RGBA", (8, 8), (10, 20, 30, 100)).save(image_path)

        class Inputs(dict):
            def to(self, device):
                return self

        def process(**kwargs):
            self.assertEqual(set(kwargs), {"images", "return_tensors"})
            self.assertEqual(kwargs["images"][0].mode, "RGB")
            return Inputs(pixel_values=torch.zeros(1, 3, 8, 8))

        encoder = captioning.BlipCaptioner.__new__(captioning.BlipCaptioner)
        encoder.device, encoder.dtype = "cpu", torch.float32
        encoder.decoding = {"do_sample": False, "num_beams": 3, "max_new_tokens": 3,
                            "repetition_penalty": 1.2, "no_repeat_ngram_size": 3}
        encoder.processor = Mock(side_effect=process)
        encoder.processor.batch_decode.return_value = ["a person"]
        generate = Mock(return_value=torch.tensor([[30522, 12, 102, 0]]))
        encoder.model = SimpleNamespace(generate=generate,
                                        config=SimpleNamespace(text_config=SimpleNamespace(sep_token_id=102, pad_token_id=0)))
        record = encoder.images([image_path])[0]
        self.assertEqual(record["blip_caption"], "a person")
        self.assertEqual(record["generated_token_count"], 2)
        self.assertFalse(record["hit_token_limit"])
        self.assertNotIn("input_ids", generate.call_args.kwargs)
        self.assertEqual(generate.call_args.kwargs["repetition_penalty"], 1.2)
        self.assertEqual(generate.call_args.kwargs["no_repeat_ngram_size"], 3)
        generate.return_value = torch.tensor([[30522, 12, 13, 14]])
        self.assertTrue(encoder.images([image_path])[0]["hit_token_limit"])

    def test_repetition_settings_are_frozen_and_changes_reject_resume(self):
        factory = Mock(wraps=CaptionEncoder)
        self.caption("--max-images", "1", encoder=factory)
        config = json.loads((self.captions / "run_config.json").read_text())
        self.assertEqual(config["decoding"]["repetition_penalty"], 1.2)
        self.assertEqual(config["decoding"]["no_repeat_ngram_size"], 3)
        self.assertEqual(factory.call_args.args[3], config["decoding"])
        for extra in [("--repetition-penalty", "1.3"), ("--no-repeat-ngram-size", "2")]:
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "settings changed"):
                self.caption(*extra)
        for extra in [("--repetition-penalty", "nan"), ("--repetition-penalty", "0"),
                      ("--no-repeat-ngram-size", "-1")]:
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.args(*extra)

    def test_partial_resume_frozen_revision_and_no_load_on_complete(self):
        self.caption("--max-images", "1")
        status = json.loads((self.captions / "status.json").read_text())
        self.assertFalse(status["complete"])
        self.assertEqual(status["n_complete"], 1)
        self.caption()
        self.assertEqual([p.stem for p in CaptionEncoder.seen], ["z", "x", "a"])
        self.assertEqual(self.resolver.call_args.args[1], "a" * 40)
        self.assertTrue(json.loads((self.captions / "status.json").read_text())["complete"])
        self.resolver.reset_mock()
        self.caption(encoder=Mock(side_effect=AssertionError("No model load on complete resume")))
        self.resolver.assert_not_called()
        records = (self.captions / "captions.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(r)["sample_id"] for r in records], ["z", "x", "a"])
        with self.assertRaisesRegex(ValueError, "settings changed"):
            self.caption("--revision", "changed")

    def test_error_keeps_completed_batches_and_empty_caption_never_commits(self):
        class Interrupted(CaptionEncoder):
            def images(self, paths):
                if paths[0].stem == "a":
                    raise RuntimeError("interrupted batch")
                return super().images(paths)

        with self.assertRaisesRegex(RuntimeError, "interrupted batch"):
            self.caption(encoder=Interrupted)
        self.assertEqual(json.loads((self.captions / "status.json").read_text())["n_complete"], 2)
        with self.assertRaisesRegex(ValueError, "Incomplete BLIP"):
            self.prepare()
        self.assertFalse(self.derived.exists())
        self.caption()
        self.assertEqual([p.stem for p in CaptionEncoder.seen], ["z", "x", "a"])

    def test_empty_and_unknown_captions_and_changed_source_are_rejected(self):
        encoder = Mock(return_value=SimpleNamespace(images=lambda paths: [
            {"blip_caption": " ", "generated_token_count": 0, "hit_token_limit": False} for _ in paths]))
        with self.assertRaisesRegex(ValueError, "Empty BLIP caption"):
            self.caption(encoder=encoder)
        self.assertEqual(json.loads((self.captions / "status.json").read_text())["n_complete"], 0)
        self.caption()
        path = self.captions / "captions.jsonl"
        saved = path.read_bytes()
        path.write_bytes(saved + saved.splitlines(keepends=True)[0])
        with self.assertRaisesRegex(ValueError, "Duplicate or unknown"):
            self.caption()
        path.write_bytes(saved)
        (self.fixture.source / "images/z.png").write_bytes(b"changed real photo")
        with self.assertRaisesRegex(ValueError, "Reference image changed"):
            self.caption()

    def test_derived_snapshot_preserves_ids_original_text_components_and_resume(self):
        self.caption()
        self.prepare("--dry-run")
        self.assertFalse(self.derived.exists())
        self.prepare()
        original, old_rows, old_prompts = common.load_experiment(self.fixture.output)
        selected, rows, prompts = common.load_experiment(self.derived)
        self.assertEqual([r["sample_id"] for r in rows], [r["sample_id"] for r in old_rows])
        self.assertEqual([r["base_prompt_id"] for r in rows], ["20", "42", "9"])
        self.assertEqual([r["original_caption"] for r in rows], [r["caption"] for r in old_rows])
        self.assertTrue(all(r["caption_source"] == "blip" for r in rows))
        self.assertEqual([p["prompt_id"] for p in prompts], [p["prompt_id"] for p in old_prompts])
        self.assertEqual(prompts[0]["prompt"], "a portrait of person z")
        self.assertEqual(prompts[1]["prompt"], "a portrait of person z, highly detailed, high quality, high resolution")
        self.assertEqual(selected["source_dataset"], original["source_dataset"])
        self.assertEqual((self.derived / "kept_pool.jsonl").read_bytes(),
                         (self.fixture.output / "kept_pool.jsonl").read_bytes())
        before = common.sha256_file(self.derived / "selection.json")
        self.prepare()
        self.assertEqual(before, common.sha256_file(self.derived / "selection.json"))
        self.assertFalse((self.derived / "images").exists())
        with (self.derived / "captioning/captions.jsonl").open("a") as f:
            f.write(" ")
        with self.assertRaisesRegex(ValueError, "provenance artifact changed"):
            common.load_experiment(self.derived)

    def test_generation_fid_validation_and_blip_clip_distances_use_base_caption(self):
        self.caption()
        self.prepare()
        args = self.fixture.generate_args()
        args.experiment_dir = self.derived
        FakePipelines().run(args)
        refs, groups = validate_groups(self.derived, self.root / "SD1.4", 1000)
        self.assertEqual(len(refs), 3)
        self.assertEqual(len(groups), 7)
        output = self.root / "blip_clip"
        clip_args = clip_evaluation.parse_args([
            "--reference-dir", str(self.derived), "--generated-dirs", str(self.root / "SD1.4"),
            "--output-dir", str(output), "--expected-count", "3", "--device", "cpu"])
        encoded_texts = []

        def tokenize(texts, truncate=False):
            encoded_texts.extend(texts)
            return fake_tokenize(texts, truncate)

        class Encoder:
            def __init__(self, *args):
                pass

            def images(self, paths):
                return np.asarray([[1., 0.]] * len(paths))

            def texts(self, tokens):
                return np.asarray([[0., 1.]] * len(tokens))

        fake_clip = SimpleNamespace(load=Mock(side_effect=AssertionError("No real weights")), tokenize=tokenize)
        with patch.dict(sys.modules, {"clip": fake_clip}), patch.object(clip_evaluation, "ClipEncoder", Encoder):
            with redirect_stdout(io.StringIO()):
                clip_evaluation.evaluate(clip_args)
        data = pd.read_csv(output / "per_image_distances.csv")
        self.assertEqual(len(data), 21)
        self.assertEqual(set(data.caption_source), {"blip"})
        self.assertNotIn(LEGACY_Y, data)
        np.testing.assert_allclose(data[X], 0)
        np.testing.assert_allclose(data[Y], 1)
        self.assertEqual(set(encoded_texts), {"a portrait of person z", "a portrait of person x", "a portrait of person a"})
        self.assertTrue((output / "embeddings/blip_captions.npz").exists())
        self.assertFalse((output / "embeddings/original_captions.npz").exists())
        with redirect_stdout(io.StringIO()):
            summary = build_plots(output / "per_image_distances.csv", output / "plots", dpi=30)
        self.assertTrue(all(r["caption_source"] == "blip" for r in summary))

    def test_legacy_distance_csv_adapts_and_mixed_caption_sources_are_rejected(self):
        rows = [dict(generator="SD1.4", model="SD1.4", modifier_name="none", base_prompt_id=i,
                     sample_id=str(i), **{X: 0.1 * i, LEGACY_Y: 0.2 * i}) for i in [1, 2]]
        data = pd.DataFrame(rows)
        validate_distances(data)
        self.assertIn(Y, data)
        self.assertEqual(set(data.caption_source), {"laion"})
        data.loc[0, "caption_source"] = "blip"
        with self.assertRaisesRegex(ValueError, "one explicit caption source"):
            validate_distances(data)

    def test_collection_deltas_baselines_and_rejection_of_unmatched_counts_or_k(self):
        original = [dict(model="model", modifier_name=modifier, k=3, n_real=3, n_generated=3,
                         precision=p, recall=r) for modifier, p, r in
                    [("none", 0.5, 0.6), ("lighting", 0.6, 0.4)]]
        blip = [dict(model="model", modifier_name=modifier, k=3, n_real=3, n_generated=3,
                     precision=p, recall=r) for modifier, p, r in
                [("none", 0.7, 0.5), ("lighting", 0.9, 0.6)]]
        rows = comparison.compare_score_rows(original, blip, ("precision", "recall"), 3)
        lighting = next(r for r in rows if r["metric"] == "precision" and r["modifier_name"] == "lighting")
        self.assertAlmostEqual(lighting["caption_delta"], 0.3)
        self.assertAlmostEqual(lighting["original_modifier_delta"], 0.1)
        self.assertAlmostEqual(lighting["blip_modifier_delta"], 0.2)
        self.assertAlmostEqual(lighting["interaction_delta"], 0.1)
        with self.assertRaisesRegex(ValueError, "complete reference/generated"):
            comparison.compare_score_rows(original, [{**r, "n_generated": 2} for r in blip], ("precision",), 3)
        with self.assertRaisesRegex(ValueError, "conditions/k"):
            comparison.compare_score_rows(original, [{**r, "k": 5} for r in blip], ("precision",), 3)
        with self.assertRaisesRegex(ValueError, "Duplicate score"):
            comparison.compare_score_rows(original + original[:1], blip, ("precision",), 3)

    def test_compare_saved_metrics_validates_manifests_and_builds_tables_and_plots(self):
        self.caption()
        self.prepare()
        results = [self.root / "original_results", self.root / "blip_results"]
        categories = sorted({p["modifier_name"] for p in common.load_experiment(self.derived)[2]})
        for reference, result_root, shift in zip((self.fixture.output, self.derived), results, (0., 0.1)):
            references = common.read_csv(reference / "metadata.csv")
            score_rows, run_records = [], []
            for generator in common.MODELS:
                generation_args = self.fixture.generate_args(generator)
                generation_args.experiment_dir = reference
                generation_args.output_dir = self.root / reference.name / generator
                FakePipelines().run(generation_args)
                run = generation_args.output_dir
                run_records.append({"directory": str(run), "run_config_sha256": common.sha256_file(run / "run_config.json"),
                                    "metadata_sha256": common.sha256_file(run / "metadata.csv")})
                folder = result_root / generator
                folder.mkdir(parents=True)
                model = json.loads((run / "run_config.json").read_text())["model"]
                common.atomic_json(folder / "config.json", {
                    "generated_dir": str(run), "selection_sha256": common.sha256_file(reference / "selection.json"),
                    "reference_metadata_sha256": common.sha256_file(reference / "metadata.csv"),
                    "generated_run_config_sha256": common.sha256_file(run / "run_config.json"),
                    "generated_metadata_sha256": common.sha256_file(run / "metadata.csv"),
                    "protocol": {"mode": "clean"}, "preprocessing": "test", "fid_calculation": "test",
                    "kid_seed": 42, "kid_subsets": 100, "kid_subset_size": 3,
                    "retained_base_prompt_ids": sorted(int(r["base_prompt_id"]) for r in references)})
                metrics = [dict(model=model, modifier_name=c, n_real=3, n_generated=3,
                                fid=1. + shift + i, kid=0.01 + shift) for i, c in enumerate(categories)]
                (folder / "scores.csv").write_bytes(common.csv_bytes(metrics))
                score_rows.extend([dict(model=model, modifier_name=c, k=3, n_real=3, n_generated=3,
                                        precision=0.5 + shift, recall=0.6) for c in categories])
            pr = result_root / "precision_recall"
            pr.mkdir()
            common.atomic_json(pr / "run_config.json", {
                "selection_sha256": common.sha256_file(reference / "selection.json"), "generation_runs": run_records,
                "feature_protocol": {"feature_layer": "mock"}, "k": [3], "distance": "euclidean",
                "distance_computation": "squared euclidean", "boundary": "<=", "self_neighbor": "exclude"})
            (pr / "scores.csv").write_bytes(common.csv_bytes(score_rows))
        args = comparison.parse_args([
            "--original-reference", str(self.fixture.output), "--blip-reference", str(self.derived),
            "--original-results", str(results[0]), "--blip-results", str(results[1]),
            "--output-dir", str(self.root / "comparison")])
        with redirect_stdout(io.StringIO()):
            args.dry_run = True
            comparison.compare(args)
            self.assertFalse(args.output_dir.exists())
            args.dry_run = False
            rows = comparison.compare(args)
        self.assertEqual(len(rows), 3 * 7 * 4)
        self.assertEqual(len(list(args.output_dir.glob("*.pdf"))), 4)
        self.assertTrue((args.output_dir / "scores.csv").exists())
        path = results[1] / "SD1.4/config.json"
        config = json.loads(path.read_text())
        config["retained_base_prompt_ids"] = [9, 20]
        common.atomic_json(path, config)
        with self.assertRaisesRegex(ValueError, "retained IDs differ"):
            comparison.compare(args)


if __name__ == "__main__":
    unittest.main()
