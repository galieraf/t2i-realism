"""Verify matched triples, cache resume, and plotting using only synthetic inputs."""
from contextlib import redirect_stdout
import io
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
from clip_distance_utils import cached_embeddings, linear_statistics, paired_cosine_distances
import evaluate_laion_face_clip_distances as evaluation
from plot_laion_face_clip_distances import X, Y, build_plots, validate_distances
from test_laion_face_experiment import Fixture, FakePipelines


def fake_tokenize(texts, truncate=False):
    values = []
    for text in texts:
        if len(text) > 100 and not truncate:
            raise RuntimeError("Input is too long for context length 77")
        values.append([1, len(text), 49407, 0])
    return torch.tensor(values)


class ClipDistanceTests(unittest.TestCase):
    def test_paired_not_all_pairs_and_normalization(self):
        generated = np.asarray([[3., 0], [0, 4.]])
        real = np.asarray([[9., 0], [0, -2.]])
        captions = np.asarray([[0., 5], [3., 4.]])
        x, y = paired_cosine_distances(generated, real, captions)
        np.testing.assert_allclose(x, [0, 2])
        np.testing.assert_allclose(y, [1, 0.2], atol=1e-6)
        with self.assertRaisesRegex(ValueError, "identical shapes"):
            paired_cosine_distances(generated[:1], real, captions)
        with self.assertRaisesRegex(ValueError, "Zero CLIP"):
            paired_cosine_distances(np.zeros_like(generated), real, captions)

    def test_cache_resume_invalidation_and_corrupt_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            encode = Mock(side_effect=lambda chunk: np.asarray([[3., 4.]] * len(chunk)))
            args = (["a", "b", "c"], ["hash_a", "hash_b", "hash_c"], "image", {"model": "test"}, Path(tmp), 2)
            first = cached_embeddings(*args, encode)
            second = cached_embeddings(*args, encode)
            self.assertEqual(encode.call_count, 2)
            np.testing.assert_array_equal(first, second)
            changed = list(args)
            changed[1] = ["hash_a", "changed", "hash_c"]
            cached_embeddings(*changed, encode)
            self.assertEqual(encode.call_count, 3)
            changed[2] = "text"
            cached_embeddings(*changed, encode)
            self.assertEqual(encode.call_count, 5)
            for path in Path(tmp).glob("*.npy"):
                np.save(path, np.zeros_like(np.load(path)))
            with self.assertRaisesRegex(ValueError, "Zero CLIP"):
                cached_embeddings(*args, encode)

    def test_original_caption_audit_and_explicit_truncation(self):
        rows = [{"base_prompt_id": i, "sample_id": str(i), "caption": text, "prompt": "modified text"}
                for i, text in enumerate(["base", "long " * 100, "base"])]
        tokenize = Mock(side_effect=fake_tokenize)
        tokens, audit = evaluation.tokenize_captions(rows, tokenize, "truncate")
        self.assertEqual(tokens.shape, (3, 4))
        self.assertEqual([row["caption_truncated"] for row in audit], [False, True, False])
        self.assertEqual(tokenize.call_count, 3)
        self.assertFalse(any("modified text" in call.args[0] for call in tokenize.call_args_list))
        with self.assertRaisesRegex(ValueError, "base_prompt_id=1"):
            evaluation.tokenize_captions(rows, fake_tokenize, "error")

    def test_line_statistics_and_degenerate_inputs(self):
        x = np.asarray([0.1, 0.3, 0.6, 1.0])
        stats = linear_statistics(x, 0.5 * x + 0.2)
        self.assertAlmostEqual(stats["slope"], 0.5)
        self.assertAlmostEqual(stats["intercept"], 0.2)
        self.assertAlmostEqual(stats["pearson_r"], 1)
        self.assertAlmostEqual(stats["spearman_rho"], 1)
        self.assertAlmostEqual(stats["r_squared"], 1)
        self.assertAlmostEqual(stats["residual_rmse"], 0)
        for x, y in [(np.ones(4), x), (x, np.ones(4))]:
            stats = linear_statistics(x, y)
            self.assertIsNone(stats["pearson_r"])
            self.assertIsNone(stats["r_squared"])

    def test_encoder_is_lazy_checks_offline_weights_and_uses_rgb(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "image.png"
            Image.new("RGBA", (8, 8), (50, 80, 100, 200)).save(path)
            seen_modes = []

            def preprocess(image):
                seen_modes.append(image.mode)
                return torch.tensor([3., 4.])

            model = SimpleNamespace(eval=Mock(), parameters=lambda: [torch.ones(1)],
                                    encode_image=Mock(side_effect=lambda inputs: inputs),
                                    encode_text=Mock(side_effect=lambda tokens: tokens))
            clip = SimpleNamespace(load=Mock(return_value=(model, preprocess)))
            encoder = evaluation.ClipEncoder(clip, "cpu", root, offline=True)
            clip.load.assert_not_called()
            with patch.object(Path, "home", return_value=root):
                with self.assertRaisesRegex(FileNotFoundError, "offline CLIP weights"):
                    encoder.images([path])
                (root / "ViT-B-32.pt").write_bytes(b"synthetic checkpoint")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    encoder.images([path])
            clip.load.assert_not_called()
            with patch.object(evaluation, "sha256_file", return_value=evaluation.CLIP_SHA256):
                with redirect_stdout(io.StringIO()):
                    images = encoder.images([path, path])
                    texts = encoder.texts([torch.tensor([1, 0]), torch.tensor([0, 1])])
            self.assertEqual(seen_modes, ["RGB", "RGB"])
            np.testing.assert_array_equal(images, [[3, 4], [3, 4]])
            np.testing.assert_array_equal(texts, [[1, 0], [0, 1]])
            clip.load.assert_called_once()
            model.eval.assert_called_once()

    def test_end_to_end_id_alignment_saved_embeddings_resume_and_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture(Path(tmp))
            fixture.prepare()
            FakePipelines().run(fixture.generate_args())
            FakePipelines().run(fixture.generate_args("SD3.5"))
            output = Path(tmp) / "clip"
            args = evaluation.parse_args([
                "--reference-dir", str(fixture.output), "--generated-dirs", str(fixture.root / "SD1.4"),
                str(fixture.root / "SD3.5"), "--output-dir", str(output), "--expected-count", "3",
                "--device", "cpu", "--batch-size", "2", "--offline"])
            encoded = {"image": [], "text": []}

            class Encoder:
                def __init__(self, *args):
                    pass

                def images(self, paths):
                    encoded["image"].extend(paths)
                    result = []
                    for path in paths:
                        if path.parent.parent == fixture.source:
                            # Frozen source order z, x, a has IDs 20, 42, 9.
                            result.append({"z": [1., 0], "x": [0., 1], "a": [-1., 0]}[path.stem])
                        else:
                            result.append([1., 0])
                    return np.asarray(result)

                def texts(self, tokens):
                    encoded["text"].extend(tokens)
                    return np.asarray([[0., 1.]] * len(tokens))

            fake_clip = SimpleNamespace(load=Mock(side_effect=AssertionError("No real model loads")),
                                        tokenize=fake_tokenize)
            with patch.dict(sys.modules, {"clip": fake_clip}), patch.object(evaluation, "ClipEncoder", Encoder):
                with redirect_stdout(io.StringIO()):
                    args.dry_run = True
                    evaluation.evaluate(args)
                    self.assertFalse(output.exists())
                    self.assertFalse((fixture.output / ".cache/clip_distances").exists())
                    args.dry_run = False
                    evaluation.evaluate(args)
                    count = {key: len(value) for key, value in encoded.items()}
                    evaluation.evaluate(args)
                    self.assertEqual(count, {key: len(value) for key, value in encoded.items()})
                    args.long_captions = "error"
                    with self.assertRaisesRegex(ValueError, "inputs/settings changed"):
                        evaluation.evaluate(args)
            fake_clip.load.assert_not_called()
            data = pd.read_csv(output / "per_image_distances.csv")
            self.assertEqual(len(data), 3 * 7 * 2)
            self.assertEqual(set(data.generator), {"SD1.4", "SD3.5"})
            # ID order in the CSV is numeric, rather than metadata order.
            expected = {9: 2., 20: 0., 42: 1.}
            for row in data.itertuples():
                self.assertAlmostEqual(getattr(row, X), expected[row.base_prompt_id])
                self.assertAlmostEqual(getattr(row, Y), 1.)
                self.assertNotIn("lighting", row.caption)
            self.assertEqual(len(encoded["text"]), 3)
            with np.load(output / "embeddings/real_images.npz", allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["base_prompt_ids"], [9, 20, 42])
                np.testing.assert_array_equal(archive["sample_ids"], ["a", "z", "x"])
                np.testing.assert_allclose(np.linalg.norm(archive["embeddings"], axis=1), 1)
            self.assertEqual(len(list((output / "embeddings/generated").rglob("*.npz"))), 14)

    def test_plotting_saved_csv_without_clip_or_torch_and_invalid_pairing(self):
        rows = [dict(generator="SD1.4", model="SD1.4", modifier_name=category, base_prompt_id=i,
                     sample_id=f"sample_{i}", caption_truncated=i == 1,
                     safety_status="blocked" if i == 2 else "passed",
                     **{X: x, Y: 0.5 * x + 0.2})
                for category in ("none", "lighting") for i, x in enumerate([0.1, 0.3, 0.6, 1.0])]
        data = pd.DataFrame(rows)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data.to_csv(root / "distances.csv", index=False)
            with patch.dict(sys.modules, {"clip": None, "torch": None}), redirect_stdout(io.StringIO()):
                summary = build_plots(root / "distances.csv", root / "plots", dpi=40)
            self.assertEqual(len(summary), 2)
            self.assertEqual(len(list((root / "plots").rglob("*.png"))), 2)
            self.assertEqual(len(list((root / "plots").rglob("*.pdf"))), 3)
            self.assertTrue((root / "plots/summary.csv").is_file())
            self.assertTrue((root / "plots/plot_index.csv").is_file())
            self.assertEqual(summary[0]["n_caption_truncated"], 1)
            self.assertEqual(summary[0]["n_blocked_or_suspected"], 1)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_distances(pd.concat([data, data.iloc[:1]]))
        with self.assertRaisesRegex(ValueError, "Incomplete paired"):
            validate_distances(data.iloc[1:].copy())
        invalid = data.copy()
        invalid.loc[0, X] = float("nan")
        with self.assertRaisesRegex(ValueError, "complete paired"):
            validate_distances(invalid)


if __name__ == "__main__":
    unittest.main()
