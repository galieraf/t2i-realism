"""Check binary dataset isolation, pairing, and one-output CPU training."""
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from PIL import Image

from classifiers import train_binary_prompt_component_classifier as binary


COMPONENTS = ["lighting", "detail_quality"]


class BinaryClassifierTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.metadata = self.root / "metadata.csv"
        self.components = self.root / "components.json"
        self.components.write_text(json.dumps({"components": [{"name": c} for c in COMPONENTS]}))
        self.rows = [dict(image_path=f"{group}_{modifier}.png", base_prompt_id=str(group),
                          seed=str(group + 1000), split=split, modifier_name=modifier)
                     for group, split in enumerate(["train", "train", "val", "val", "test", "test"])
                     for modifier in ("none", *COMPONENTS)]
        self.args = SimpleNamespace(metadata=str(self.metadata), component="lighting", seed=42,
                                    max_train_images=None, max_val_images=None, max_test_images=None)

    def write_metadata(self):
        with self.metadata.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=self.rows[0].keys())
            writer.writeheader()
            writer.writerows(self.rows)

    def prepare(self):
        self.write_metadata()
        return binary.prepare_binary_splits(self.args, COMPONENTS)

    def test_only_baseline_and_selected_component_with_original_splits(self):
        for component in COMPONENTS:
            self.args.component = component
            splits, labels, source, counts = self.prepare()
            self.assertEqual(labels, [f"label_{component}"])
            self.assertEqual(source, "modifier_name")
            for split, rows in splits.items():
                self.assertEqual(len(rows), 4)
                self.assertEqual(counts[split]["negative"], 2)
                self.assertEqual(counts[split]["positive"], 2)
                self.assertEqual(counts[split]["excluded_other_modifiers"], 2)
                self.assertEqual({row["modifier_name"] for row in rows}, {"none", component})
                self.assertTrue(all(row["split"] == split for row in rows))
                self.assertEqual(sum(row[labels[0]] for row in rows), 2)

    def test_label_columns_exclude_combinations(self):
        for row in self.rows:
            modifier = row.pop("modifier_name")
            row.update({f"label_{c}": int(c == modifier) for c in COMPONENTS})
        self.rows.append({**self.rows[0], "image_path": "combination.png",
                          "label_lighting": 1, "label_detail_quality": 1})
        splits, _, source, _ = self.prepare()
        self.assertEqual(source, "columns")
        self.assertNotIn("combination.png", [row["image_path"] for rows in splits.values() for row in rows])
        self.assertEqual(sum(map(len, splits.values())), 12)

    def test_missing_pair_member_rejected(self):
        self.rows.pop(1)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.prepare()

    def test_duplicate_pair_member_rejected(self):
        self.rows.append(dict(self.rows[0]))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.prepare()

    def test_seed_mismatch_rejected(self):
        self.rows[1]["seed"] = "different"
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.prepare()

    def test_repeated_generations_pair_by_seed(self):
        self.rows.extend([{**row, "seed": str(int(row["seed"]) + 100),
                           "image_path": "repeat_" + row["image_path"]}
                          for row in self.rows.copy()])
        splits, _, _, counts = self.prepare()
        self.assertEqual(len(splits["train"]), 8)
        self.assertEqual(counts["train"]["positive"], 4)

    def test_split_leakage_rejected(self):
        self.rows[1]["split"] = "val"
        with self.assertRaisesRegex(ValueError, "data leakage"):
            self.prepare()

    def test_invalid_or_partial_splits_rejected(self):
        for value in ("", "validation"):
            self.rows[0]["split"] = value
            with self.assertRaises(ValueError):
                self.prepare()

    def test_grouped_fallback_matches_full_metadata_assignment(self):
        self.rows.extend([{**row, "base_prompt_id": str(group), "seed": str(1000 + group),
                           "image_path": f"{group}_{row['modifier_name']}.png"}
                          for group in range(6, 20) for row in self.rows[:3]])
        for row in self.rows:
            row.pop("split")
        # This group has only an excluded component but must participate in
        # the initial group split, just as in the multi-label experiment.
        self.rows.append({**self.rows[2], "base_prompt_id": "99", "seed": "1099"})
        self.write_metadata()
        full_rows, _, _ = binary.shared.read_metadata(self.metadata, COMPONENTS)
        full_splits = binary.shared.get_splits(full_rows, 42, 0.70, 0.15)
        expected = {row["image_path"]: split for split, rows in full_splits.items()
                    for row in rows if row["base_prompt_id"] != "99"}
        splits, _, _, _ = self.prepare()
        for split, rows in splits.items():
            self.assertTrue(all(expected[row["image_path"]] == split for row in rows))
        groups = [{row["base_prompt_id"] for row in rows} for rows in splits.values()]
        self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])

    def test_empty_filtered_split_rejected(self):
        self.rows = [row for row in self.rows
                     if row["split"] != "val" or row["modifier_name"] == "detail_quality"]
        with self.assertRaisesRegex(ValueError, "No baseline/lighting pairs in val"):
            self.prepare()

    def test_limits_preserve_pairs_and_balance(self):
        self.args.max_train_images = 3
        first, _, _, _ = self.prepare()
        second, _, _, _ = self.prepare()
        self.assertEqual(first, second)
        self.assertEqual(len(first["train"]), 2)
        self.assertEqual({row["label_lighting"] for row in first["train"]}, {0, 1})
        self.assertEqual(len({row["base_prompt_id"] for row in first["train"]}), 1)
        self.args.max_train_images = 1
        with self.assertRaisesRegex(ValueError, "at least 2"):
            self.prepare()

    def test_unknown_component_and_missing_group_rejected(self):
        self.args.component = "typo"
        with self.assertRaisesRegex(ValueError, "Unknown component"):
            self.prepare()
        self.args.component = "lighting"
        self.rows[0]["base_prompt_id"] = ""
        with self.assertRaisesRegex(ValueError, "base_prompt_id"):
            self.prepare()

    def test_conflicting_modifier_and_labels_rejected(self):
        for row in self.rows:
            row.update({f"label_{c}": int(c == row["modifier_name"]) for c in COMPONENTS})
        self.rows[0]["label_lighting"] = 1
        with self.assertRaisesRegex(ValueError, "disagree"):
            self.prepare()

    def argv(self, *extra):
        return ["binary", "--component", "lighting", "--metadata", str(self.metadata),
                "--image-root", str(self.root), "--components-json", str(self.components),
                "--output-dir", str(self.root / "output"), *extra]

    def create_selected_images(self):
        for row in self.rows:
            if row["modifier_name"] in ("none", "lighting"):
                Image.new("RGB", (4, 4), "white").save(self.root / row["image_path"])
        self.write_metadata()

    def test_dry_run_checks_only_selected_images_without_loading_model(self):
        self.create_selected_images()
        with patch.object(sys, "argv", self.argv("--dry-run")), \
                patch.object(binary.shared, "build_model") as build, \
                contextlib.redirect_stdout(io.StringIO()):
            binary.main()
        build.assert_not_called()
        self.assertFalse((self.root / "output").exists())
        (self.root / self.rows[0]["image_path"]).unlink()
        with patch.object(sys, "argv", self.argv("--dry-run")), self.assertRaises(FileNotFoundError):
            binary.main()

    def test_single_output_training_and_reports(self):
        self.create_selected_images()
        transform = binary.shared.transforms.ToTensor()
        model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(48, 1))
        with patch.object(sys, "argv", self.argv("--smoke-test")), \
                patch.object(binary.shared, "build_model", return_value=model) as build, \
                patch.object(binary.shared, "build_transforms", return_value=(transform, transform)), \
                patch.object(torch.cuda, "is_available", return_value=False), \
                contextlib.redirect_stdout(io.StringIO()):
            binary.main()
        build.assert_called_once_with("vit_b_16", 1)
        output = self.root / "output"
        checkpoint = torch.load(output / "best_model.pt", weights_only=True)
        self.assertEqual(checkpoint["label_columns"], ["label_lighting"])
        self.assertEqual(checkpoint["args"]["component"], "lighting")
        config = json.loads((output / "config.json").read_text())
        self.assertEqual(config["positive_class"], "lighting")
        self.assertEqual(config["task"], "binary_component")
        with (output / "selected_metadata.csv").open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 12)
        self.assertEqual({row["modifier_name"] for row in rows}, {"none", "lighting"})
        with (output / "history.csv").open() as file:
            history = list(csv.DictReader(file))
        for split in ("val", "test"):
            result = json.loads((output / f"{split}_metrics.json").read_text())
            for key in ("f1", "auroc", "eer", "accuracy", "balanced_accuracy"):
                self.assertIsNotNone(result[key])
                self.assertIn(f"val_{key}", history[0])
            self.assertEqual(result["accuracy"], result["balanced_accuracy"])
            self.assertEqual(result["f1"], result["macro_f1"])
            self.assertAlmostEqual(result["auroc"], 0.5)
            self.assertAlmostEqual(result["eer"], 0.5)
            matrix = result["per_label"]["label_lighting"]["confusion_matrix"]
            self.assertEqual([sum(row) for row in matrix], [2, 2])
            with Image.open(output / f"{split}_confusion_matrices.png") as image:
                image.verify()
            with (output / f"{split}_per_label_metrics.csv").open() as file:
                self.assertEqual(len(list(csv.DictReader(file))), 1)
        validation = json.loads((output / "val_metrics.json").read_text())
        self.assertEqual(checkpoint["best_val_macro_f1"], validation["f1"])


if __name__ == "__main__":
    unittest.main()
