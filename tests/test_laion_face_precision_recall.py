"""Offline pipeline tests with temporary images and a tiny feature encoder."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/laion_face"))
import laion_face_experiment as common
import evaluate_laion_face_precision_recall as evaluation
import precision_recall_data as inventory
import vgg16_features as vgg


class Fixture:
    def __init__(self, root):
        self.root = Path(root)
        self.source, self.reference = self.root / "source", self.root / "reference"
        self.generated = self.root / "generated"
        (self.source / "images").mkdir(parents=True)
        self.reference.mkdir()
        references = []
        for index, identity in enumerate((20, 42, 9, 17, 5, 66)):
            path = self.source / f"images/real-{identity}.png"
            Image.new("RGB", (32, 40), (10 + index * 25, 15, 70)).save(path)
            references.append({"base_prompt_id": identity, "sample_id": f"000-sample-{identity}",
                               "caption": f"  Original caption {identity}  ",
                               "image_path": path.relative_to(self.source).as_posix(),
                               "sha256": common.sha256_file(path), "review_decision": "keep"})
        (self.reference / "metadata.csv").write_bytes(common.csv_bytes(references))
        components = {"components": [{"name": "lighting", "text": "natural shadows"},
                                      {"name": "detail_quality", "text": "highly detailed"}]}
        prompt_files = common.build_prompt_files(references, components)
        for filename, content in prompt_files.items():
            path = self.reference / filename
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(common.json_bytes(content))
        (self.reference / "kept_pool.jsonl").write_text("".join(json.dumps(r) + "\n" for r in references))
        selection = {"schema_version": 1, "source_dataset": str(self.source), "n_selected": len(references),
                     "selected_sample_ids": [row["sample_id"] for row in references],
                     "artifact_sha256": {name: common.sha256_file(self.reference / name) for name in common.ARTIFACTS}}
        (self.reference / "selection.json").write_bytes(common.json_bytes(selection))
        self.prompts = prompt_files["prompts/prompts_v2.json"]
        self.runs = []
        for run_index, label in enumerate(("custom_A", "custom_B")):
            directory = self.generated / label
            (directory / "images").mkdir(parents=True)
            config = {"schema_version": 1, "model": f"test-org/{label}", "generator": label,
                      "width": 32, "height": 40, "seed_offset": 1000, "num_inference_steps": 4,
                      "guidance_scale": 1., "selection_sha256": common.sha256_file(self.reference / "selection.json"),
                      "prompts_sha256": selection["artifact_sha256"]["prompts/prompts_v2.json"]}
            (directory / "run_config.json").write_bytes(common.json_bytes(config))
            rows, tokens = [], []
            for index, prompt in enumerate(self.prompts):
                seed = prompt["base_prompt_id"] + 1000
                path = directory / f"images/p{prompt['prompt_id']:04d}_s{seed:04d}.png"
                Image.new("RGB", (32, 40), (10 + index * 9, 20 + run_index * 45, 60)).save(path)
                rows.append({"image_path": path.relative_to(directory).as_posix(), "seed": seed,
                             "split": "test", "model": config["model"], **{key: prompt[key] for key in (
                                 "prompt_id", "base_prompt_id", "base_prompt", "modifier_name", "modifier_text", "prompt")}})
                tokens.append({"prompt_id": prompt["prompt_id"], "sample_id": prompt["sample_id"],
                               "modifier_name": prompt["modifier_name"], "tokenizer": "test",
                               "modifier_status": "none" if prompt["modifier_name"] == "none" else "partial",
                               "truncated": str(prompt["modifier_name"] != "none")})
            (directory / "metadata.csv").write_bytes(common.csv_bytes(rows))
            (directory / "token_lengths.csv").write_bytes(common.csv_bytes(tokens))
            self.runs.append(directory)

    def args(self, *extra):
        return evaluation.parse_args([
            "--reference-dir", str(self.reference), "--generated-root", str(self.generated),
            "--output-dir", str(self.root / "evaluation"), "--cache-dir", str(self.root / "cache"),
            "--weights-dir", str(self.root / "weights"), "--expected-count", "6", "--k", "1", "3",
            "--batch-size", "4", "--chunk-size", "2", "--device", "cpu", "--offline",
            "--paired-repeats", "2", *extra])

    def snapshot(self):
        return {str(path): common.sha256_file(path)
                for directory in (self.source, self.reference, self.generated)
                for path in directory.rglob("*") if path.is_file()}


class FakeEncoder:
    calls = []

    def __init__(self, *args, **kwargs):
        pass

    def protocol(self):
        return {"feature_dimension": 4, "checkpoint": "test-only-no-weights",
                "checkpoint_sha256": "f" * 64, "feature_layer": vgg.FEATURE_LAYER,
                "preprocessing": vgg.PREPROCESSING}

    def images(self, paths):
        self.calls.extend(map(str, paths))
        result = []
        for path in paths:
            with Image.open(path) as image:
                result.append([*np.asarray(image.convert("RGB"))[0, 0].astype(float) / 255, 2.])
        return np.array(result, dtype=np.float32)


class PipelineTests(unittest.TestCase):
    def run_evaluation(self, args):
        with redirect_stdout(io.StringIO()):
            return evaluation.evaluate(args, encoder_factory=FakeEncoder)

    def test_discovery_fixed_reference_metadata_deltas_stability_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture(tmp)
            before = fixture.snapshot()
            FakeEncoder.calls = []
            rows = self.run_evaluation(fixture.args())
            self.assertEqual(len(rows), 12)  # two discovered custom models * three categories * two k.
            self.assertEqual(len({row["reference_id"] for row in rows}), 1)
            self.assertEqual({row["n_real"] for row in rows}, {6})
            self.assertEqual({row["n_generated"] for row in rows}, {6})
            self.assertEqual({row["model"] for row in rows}, {"test-org/custom_A", "test-org/custom_B"})
            scores = {(row["condition"], row["k"]): row for row in rows}
            for row in rows:
                baseline = scores[(row["baseline_condition"], row["k"])]
                self.assertEqual(row["delta_precision"], row["precision"] - baseline["precision"])
                self.assertEqual(row["delta_recall"], row["recall"] - baseline["recall"])
            output = fixture.root / "evaluation"
            manifest = common.read_csv(output / "generated_manifest.csv")
            self.assertEqual(len(manifest), 36)
            for row in manifest:
                self.assertEqual(row["real_id"], f"000-sample-{row['base_prompt_id']}")
                self.assertEqual(int(row["generation_seed"]), int(row["base_prompt_id"]) + 1000)
                self.assertEqual(row["model"], f"test-org/{row['run']}")
                self.assertEqual(row["caption"], f"  Original caption {row['base_prompt_id']}  ")
                self.assertTrue(json.loads(row["tokenizer_audit"]))
            references = common.read_csv(output / "reference_manifest.csv")
            self.assertEqual([int(row["base_prompt_id"]) for row in references], [5, 9, 17, 20, 42, 66])
            paired = common.read_csv(output / "paired_scores.csv")
            self.assertEqual(len(paired), 24)
            self.assertEqual({int(row["n_real"]) for row in paired}, {6})
            self.assertEqual({int(row["n_generated"]) for row in paired}, {4})
            draws = json.loads((output / "paired_draws.json").read_text())
            self.assertEqual(len(draws["draws"]), 2)
            self.assertEqual(len(draws["common_base_prompt_ids"]), 6)
            self.assertEqual(fixture.snapshot(), before)
            encoded = len(FakeEncoder.calls)
            self.assertEqual(encoded, 42)
            self.assertEqual(rows, self.run_evaluation(fixture.args()))
            self.assertEqual(len(FakeEncoder.calls), encoded)
            with self.assertRaisesRegex(ValueError, "settings changed"):
                self.run_evaluation(fixture.args("--seed", "99"))

    def test_dry_run_does_not_load_encoder_write_outputs_or_touch_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture(tmp)
            before = fixture.snapshot()
            with redirect_stdout(io.StringIO()):
                evaluation.evaluate(fixture.args("--dry-run"), encoder_factory=Mock(side_effect=AssertionError))
            for name in ("evaluation", "cache", "weights"):
                self.assertFalse((fixture.root / name).exists())
            self.assertEqual(fixture.snapshot(), before)

    def test_missing_file_strict_audit_and_skip_keeps_full_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture(tmp)
            metadata = common.read_csv(fixture.runs[0] / "metadata.csv")
            missing = next(row for row in metadata if row["modifier_name"] == "lighting")
            (fixture.runs[0] / missing["image_path"]).unlink()
            with self.assertRaisesRegex(ValueError, "missing/invalid"):
                self.run_evaluation(fixture.args())
            audit = json.loads((fixture.root / "evaluation/audit.json").read_text())
            self.assertEqual(audit["excluded_images"][0]["reason"], "missing_file")
            self.assertFalse((fixture.root / "weights").exists())
            rows = self.run_evaluation(fixture.args("--missing-policy", "skip"))
            for row in rows:
                self.assertEqual(row["n_real"], 6)
                self.assertFalse(row["equal_generated_counts_across_conditions"])
                if row["condition"] == "custom_A/lighting":
                    self.assertEqual(row["n_generated"], 5)
                    self.assertEqual(row["excluded_images"][0]["real_id"], f"000-sample-{missing['base_prompt_id']}")
                    self.assertFalse(row["same_ids_as_baseline"])
            draws = json.loads((fixture.root / "evaluation/paired_draws.json").read_text())
            self.assertNotIn(int(missing["base_prompt_id"]), draws["common_base_prompt_ids"])

    def test_missing_metadata_corrupt_images_and_unlisted_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture(tmp)
            path = fixture.runs[0] / "metadata.csv"
            rows = common.read_csv(path)
            missing = rows.pop()
            (fixture.runs[0] / rows[0]["image_path"]).write_bytes(b"not an image")
            path.write_bytes(common.csv_bytes(rows))
            inputs = inventory.load_inputs(fixture.reference, fixture.runs, 6)
            self.assertEqual(len(inputs["audit"]["excluded_images"]), 2)
            reasons = [row["reason"] for row in inputs["audit"]["excluded_images"]]
            self.assertIn("missing_metadata_row", reasons)
            self.assertTrue(any(reason.startswith("invalid_image") for reason in reasons))
            self.assertEqual(len(inputs["audit"]["unlisted_images"]), 1)
            self.assertEqual(inputs["audit"]["unlisted_images"][0]["image_path"],
                             str((fixture.runs[0] / missing["image_path"]).resolve()))

    def test_invalid_metadata_duplicate_ids_and_different_reference_are_fatal(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture(tmp)
            path = fixture.runs[0] / "metadata.csv"
            original = common.read_csv(path)
            for key, value in (("seed", -1), ("model", "wrong"), ("prompt", "wrong"),
                               ("base_prompt_id", -1), ("modifier_name", "wrong")):
                rows = [dict(row) for row in original]
                rows[0][key] = value
                path.write_bytes(common.csv_bytes(rows))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    inventory.load_inputs(fixture.reference, fixture.runs, 6)
            path.write_bytes(common.csv_bytes(original + [original[0]]))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                inventory.load_inputs(fixture.reference, fixture.runs, 6)
            path.write_bytes(common.csv_bytes(original))
            config_path = fixture.runs[0] / "run_config.json"
            config = json.loads(config_path.read_text())
            config["selection_sha256"] = "0" * 64
            config_path.write_bytes(common.json_bytes(config))
            with self.assertRaisesRegex(ValueError, "different reference"):
                inventory.load_inputs(fixture.reference, fixture.runs, 6)

    def test_content_duplicates_are_audited_and_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture(tmp)
            rows = common.read_csv(fixture.runs[0] / "metadata.csv")
            (fixture.runs[0] / rows[1]["image_path"]).write_bytes((fixture.runs[0] / rows[0]["image_path"]).read_bytes())
            inputs = inventory.load_inputs(fixture.reference, fixture.runs, 6)
            self.assertEqual(sum(len(c["images"]) for c in inputs["conditions"]), 36)
            self.assertTrue(inputs["audit"]["exact_content_duplicates"])

    def test_real_corruption_and_output_overlap_are_fatal(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture(tmp)
            for destination in (fixture.reference, fixture.source / "results", fixture.runs[0] / "images"):
                with self.assertRaisesRegex(ValueError, "overlaps"):
                    self.run_evaluation(fixture.args("--output-dir", str(destination)))
            next((fixture.source / "images").iterdir()).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Reference image changed"):
                inventory.load_inputs(fixture.reference, fixture.runs, 6)


class VGGFeatureTests(unittest.TestCase):
    def test_offline_missing_and_wrong_checkpoint_never_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "weights"
            with patch("torch.hub.download_url_to_file", side_effect=AssertionError("network")):
                with self.assertRaisesRegex(FileNotFoundError, "offline"):
                    vgg.VGG16Encoder(root, offline=True).protocol()
                self.assertFalse(root.exists())
                root.mkdir()
                (root / vgg.CHECKPOINT).write_bytes(b"wrong checkpoint")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    vgg.VGG16Encoder(root, offline=True).protocol()

    def test_fc2_relu_layer_rgb_preprocessing_eval_and_no_normalization(self):
        from torch import nn
        from torchvision.models import VGG16_Weights
        model = nn.Module()
        model.features = nn.AdaptiveAvgPool2d(1)
        model.avgpool = nn.Identity()
        model.classifier = nn.Sequential(nn.Linear(3, 4), nn.ReLU(True), nn.Dropout(.9),
                                         nn.Linear(4, 4096), nn.ReLU(True), nn.Dropout(.9), nn.Linear(4096, 2))
        with torch.no_grad():
            model.classifier[3].weight.zero_()
            model.classifier[3].bias.copy_(torch.linspace(-1, 1, 4096))
        model.load_state_dict = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / vgg.CHECKPOINT).write_bytes(b"mocked checkpoint")
            path = root / "gray.png"
            Image.new("L", (45, 70), 128).save(path)
            with patch.object(vgg, "sha256_file", return_value="397923af" + "0" * 56), \
                    patch("torchvision.models.vgg16", return_value=model), \
                    patch("torch.load", return_value={}) as load:
                encoder = vgg.VGG16Encoder(root, offline=True)
                result = encoder.images([path, path])
                self.assertEqual(result.shape, (2, 4096))
                self.assertFalse(model.training)
                np.testing.assert_allclose(result[0], np.maximum(np.linspace(-1, 1, 4096), 0), atol=1e-6)
                np.testing.assert_array_equal(result[0], result[1])
                self.assertGreater(np.linalg.norm(result[0]), 1)
                self.assertTrue(load.call_args.kwargs["weights_only"])
                protocol = encoder.protocol()
                self.assertEqual(protocol["weights"], "VGG16_Weights.IMAGENET1K_V1")
                self.assertEqual(protocol["feature_layer"], vgg.FEATURE_LAYER)
                self.assertFalse(protocol["l2_normalization"])
                with Image.open(path) as gray:
                    tensor = encoder.preprocess(gray.convert("RGB"))
                    torch.testing.assert_close(tensor, VGG16_Weights.IMAGENET1K_V1.transforms()(gray.convert("RGB")))
                self.assertEqual(tuple(tensor.shape), (3, 224, 224))
                expected = (torch.tensor([128 / 255] * 3) - torch.tensor(vgg.PREPROCESSING["mean"])) / torch.tensor(vgg.PREPROCESSING["std"])
                torch.testing.assert_close(tensor[:, 0, 0], expected)
                raw = model.classifier[:4](torch.ones((1, 3)))
                self.assertLess(raw.min().item(), 0)

    def test_cache_preserves_raw_values_and_invalidates_on_protocol_or_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            items = [{"image_path": f"unused-{i}", "sha256": str(i)} for i in range(5)]
            protocol = {"feature_dimension": 2, "layer": "fc2"}
            encode = Mock(side_effect=lambda paths: np.full((len(paths), 2), 7, dtype=np.float32))
            result = vgg.cached_features(items, protocol, Path(tmp), 2, encode)
            self.assertIsInstance(result, np.memmap)
            np.testing.assert_array_equal(result, np.full((5, 2), 7))
            self.assertEqual(encode.call_count, 3)
            vgg.cached_features(items, protocol, Path(tmp), 2, encode)
            self.assertEqual(encode.call_count, 3)
            vgg.cached_features(items, {**protocol, "layer": "pre-relu"}, Path(tmp), 2, encode)
            self.assertEqual(encode.call_count, 6)
            changed = [dict(item) for item in items]
            changed[0]["sha256"] = "changed-content"
            vgg.cached_features(changed, protocol, Path(tmp), 2, encode)
            self.assertEqual(encode.call_count, 7)

    def test_cache_resumes_completed_batches_and_rejects_invalid_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            items = [{"image_path": f"unused-{i}", "sha256": str(i)} for i in range(4)]
            protocol = {"feature_dimension": 2}
            encode = Mock(side_effect=[np.ones((2, 2), dtype=np.float32), RuntimeError("interrupted")])
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                vgg.cached_features(items, protocol, Path(tmp), 2, encode)
            resumed = Mock(return_value=np.full((2, 2), 3, dtype=np.float32))
            features = vgg.cached_features(items, protocol, Path(tmp), 2, resumed)
            self.assertEqual(resumed.call_count, 1)
            np.testing.assert_array_equal(features, [[1, 1], [1, 1], [3, 3], [3, 3]])
            with self.assertRaisesRegex(ValueError, "Invalid VGG"):
                vgg.cached_features(items, {"feature_dimension": 3}, Path(tmp), 2,
                                    lambda paths: np.full((len(paths), 3), np.nan))


if __name__ == "__main__":
    unittest.main()
