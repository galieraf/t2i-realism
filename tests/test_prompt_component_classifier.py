"""Numeric metric checks and a tiny CPU training/reporting integration test."""

import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "classifier", ROOT / "classifiers/train_prompt_component_classifier.py"
)
classifier = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(classifier)


class MetricTests(unittest.TestCase):
    def evaluate(self, targets, scores, threshold=0.5):
        return classifier.metrics(
            torch.tensor(targets).reshape(-1, 1),
            torch.tensor(scores).reshape(-1, 1), ["label_test"], threshold,
        )

    def test_perfect_reversed_and_tied_rankings(self):
        for scores, auroc, eer in [
            ([0.1, 0.2, 0.8, 0.9], 1.0, 0.0),
            ([0.9, 0.8, 0.2, 0.1], 0.0, 1.0),
            ([0.5, 0.5, 0.5, 0.5], 0.5, 0.5),
            ([0.1, 0.5, 0.5, 0.9], 0.875, 0.25),
        ]:
            with self.subTest(scores=scores):
                result = self.evaluate([0, 0, 1, 1], scores)
                self.assertAlmostEqual(result["macro_auroc"], auroc)
                self.assertAlmostEqual(result["macro_eer"], eer)

    def test_interpolated_eer_and_imbalanced_accuracy(self):
        result = self.evaluate([1, 0, 0, 0], [0.8, 0.9, 0.4, 0.1])
        label = result["per_label"]["label_test"]
        self.assertAlmostEqual(label["auroc"], 2 / 3)
        self.assertAlmostEqual(label["eer"], 1 / 3)
        self.assertAlmostEqual(label["balanced_accuracy"], 5 / 6)
        self.assertAlmostEqual(label["accuracy"], 3 / 4)
        self.assertAlmostEqual(label["f1"], 2 / 3)
        self.assertEqual(label["confusion_matrix"], [[2, 1], [0, 1]])

    def test_threshold_changes_decisions_but_not_ranking(self):
        low = self.evaluate([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4], 0.25)
        high = self.evaluate([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4], 0.5)
        self.assertEqual(low["macro_f1"], 1.0)
        self.assertEqual(high["macro_f1"], 0.0)
        for name in ("macro_auroc", "micro_auroc", "macro_eer", "micro_eer"):
            self.assertEqual(low[name], high[name])
        boundary = self.evaluate([0, 1], [0.1, 0.5])
        self.assertEqual(boundary["macro_f1"], 1.0)

    def test_multilabel_aggregates(self):
        result = classifier.metrics(
            torch.tensor([[1, 0], [0, 1], [1, 1]]),
            torch.tensor([[0.9, 0.1], [0.6, 0.8], [0.7, 0.2]]), ["a", "b"],
        )
        self.assertAlmostEqual(result["macro_f1"], (0.8 + 2 / 3) / 2)
        self.assertAlmostEqual(result["micro_f1"], 0.75)
        self.assertAlmostEqual(result["hamming_accuracy"], 2 / 3)
        self.assertAlmostEqual(result["exact_match_accuracy"], 1 / 3)
        self.assertAlmostEqual(result["macro_balanced_accuracy"], 0.625)
        self.assertAlmostEqual(result["macro_auroc"], 1.0)
        self.assertAlmostEqual(result["micro_auroc"], 0.875)
        self.assertAlmostEqual(result["macro_eer"], 0.0)
        self.assertAlmostEqual(result["micro_eer"], 0.25)

    def test_auc_against_pairwise_definition(self):
        generator = torch.Generator().manual_seed(42)
        for _ in range(20):
            targets = torch.tensor([0] * 7 + [1] * 3)
            scores = torch.randint(0, 5, (10,), generator=generator) / 4
            differences = scores[targets == 1, None] - scores[targets == 0]
            expected = ((differences > 0).double()
                        + 0.5 * (differences == 0).double()).mean().item()
            self.assertAlmostEqual(
                classifier.binary_ranking_metrics(targets, scores)["auroc"], expected
            )

    def test_single_class_and_macro_exclusion(self):
        for targets in ([0, 0], [1, 1]):
            result = self.evaluate(targets, [0.2, 0.8])
            for name in ("macro_auroc", "micro_auroc", "macro_eer",
                         "micro_eer", "macro_balanced_accuracy"):
                self.assertIsNone(result[name])
            self.assertEqual(result["valid_binary_labels"], 0)
            json.dumps(result, allow_nan=False)
        result = classifier.metrics(
            torch.tensor([[0, 0], [0, 1]]),
            torch.tensor([[0.1, 0.1], [0.1, 0.9]]), ["absent", "both"],
        )
        self.assertEqual(result["valid_binary_labels"], 1)
        self.assertEqual(result["macro_auroc"], 1.0)
        self.assertEqual(result["macro_balanced_accuracy"], 1.0)
        self.assertEqual(result["macro_eer"], 0.0)

    def test_invalid_probabilities_rejected(self):
        for score in (float("nan"), float("inf"), -0.1, 1.1):
            with self.subTest(score=score), self.assertRaises(ValueError):
                self.evaluate([0, 1], [0.2, score])

    def test_run_epoch_retains_probabilities(self):
        scores = torch.tensor([[0.1], [0.2], [0.3], [0.4]])
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(torch.logit(scores), torch.tensor([[0.], [0.], [1.], [1.]])),
            batch_size=3,
        )
        result = classifier.run_epoch(
            torch.nn.Identity(), loader, torch.nn.BCEWithLogitsLoss(), None,
            torch.device("cpu"), ["label_test"], 0.5, False,
        )
        self.assertEqual(result["macro_f1"], 0.0)
        self.assertEqual(result["macro_auroc"], 1.0)
        self.assertEqual(result["macro_eer"], 0.0)
        self.assertAlmostEqual(result["loss"], torch.nn.functional.binary_cross_entropy(
            scores, torch.tensor([[0.], [0.], [1.], [1.]])
        ).item())


class ReportingTests(unittest.TestCase):
    def test_tiny_training_writes_checkpoint_history_and_reports(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            Image.new("RGB", (4, 4), "white").save(root / "image.png")
            metadata = root / "metadata.csv"
            with metadata.open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=["image_path", "split", "label_a", "label_b"])
                writer.writeheader()
                for split in ("train", "val", "test"):
                    for present in (0, 1):
                        writer.writerow(dict(image_path="image.png", split=split,
                                             label_a=present, label_b=0))
            components = root / "components.json"
            components.write_text(json.dumps({"components": [{"name": "a"}, {"name": "b"}]}))
            output = root / "output"
            output.mkdir()
            (output / "history.csv").write_text("old,incompatible,header\n")
            transform = classifier.transforms.ToTensor()
            model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(48, 2))
            argv = ["classifier", "--metadata", str(metadata), "--image-root", str(root),
                    "--output-dir", str(output), "--components-json", str(components),
                    "--epochs", "2", "--batch-size", "2", "--num-workers", "0"]
            with patch.object(sys, "argv", argv), \
                    patch.object(classifier, "build_model", return_value=model), \
                    patch.object(classifier, "build_transforms", return_value=(transform, transform)), \
                    patch.object(torch.cuda, "is_available", return_value=False), \
                    contextlib.redirect_stdout(io.StringIO()):
                classifier.main()
            checkpoint = torch.load(output / "best_model.pt", weights_only=True)
            with (output / "history.csv").open() as file:
                history = list(csv.DictReader(file))
            self.assertEqual(len(history), 2)
            for split in ("train", "val"):
                for metric in ("macro_f1", "macro_auroc", "macro_eer", "macro_balanced_accuracy",
                               "hamming_accuracy", "exact_match_accuracy"):
                    self.assertIn(f"{split}_{metric}", history[0])
            for split in ("val", "test"):
                report = json.loads((output / f"{split}_metrics.json").read_text())
                self.assertEqual(report["checkpoint_epoch"], checkpoint["epoch"])
                self.assertIsNone(report["per_label"]["label_b"]["auroc"])
                self.assertEqual(report["per_label"]["label_a"]["auroc"], 0.5)
                with (output / f"{split}_per_label_metrics.csv").open() as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual(rows[1]["auroc"], "")
                self.assertEqual(sum(report["per_label"]["label_a"][key]
                                     for key in ("tp", "tn", "fp", "fn")), 2)
                with Image.open(output / f"{split}_confusion_matrices.png") as image:
                    image.verify()


if __name__ == "__main__":
    unittest.main()
