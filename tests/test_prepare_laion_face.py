import argparse
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
import sys
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prepare_laion_face", ROOT / "scripts/prepare_laion_face.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
sys.modules["prepare_laion_face"] = module
evaluator = module.load_module("evaluate_laion_face_fid", ROOT / "scripts/evaluate_laion_face_fid.py")


class LaionPreparationTests(unittest.TestCase):
    def test_verified_candidates_are_repeatable_and_exclude_nonfaces(self):
        import torch
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ids = root / "ids.pth"
            torch.save([[1, 2, 3, 4]], ids)
            parquet = root / "meta.parquet"
            pq.write_table(pa.Table.from_pylist([
                {"SAMPLE_ID": sid, "URL": f"https://example.com/{sid}", "TEXT": caption}
                for sid, caption in [(1, "one"), (2, "two"), (3, "three"), (4, " "), (5, "not a face")]
            ]), parquet)
            selections = []
            for name in ["first", "second"]:
                args = argparse.Namespace(output_dir=root / name, cache_dir=root / "cache",
                                          parquet=parquet, face_ids=ids, shard=0, seed=42, candidates=10)
                module.metadata(args)
                selections.append(json.loads((args.output_dir / "candidates.json").read_text()))
            self.assertEqual(selections[0], selections[1])
            self.assertEqual({r["sample_id"] for r in selections[0]}, {1, 2, 3})

    def test_resume_deduplication_and_generator_compatibility(self):
        def fake_fetch(row, *args):
            sid = row["sample_id"]
            if sid == 2:
                return None, None, "HTTP 404"
            # IDs 1 and 3 are the same decoded image.
            color = 1 if sid in [1, 3] else sid
            image = Image.new("RGB", (8, 8), (color, 0, 0))
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            png = buffer.getvalue()
            sha = hashlib.sha256(png).hexdigest()
            return {"width": 8, "height": 8, "sha256": sha,
                    "source_sha256": sha, "pixel_sha256": str(color)}, png, None

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            module.atomic_json(root / "candidates.json", [
                {"sample_id": i, "url": f"https://example.com/{i}", "caption": f"caption {i}",
                 "nsfw": None, "license": None} for i in range(1, 7)
            ])
            args = argparse.Namespace(output_dir=root, count=3, workers=2, timeout=1,
                                      max_mb=1, min_side=1, max_attempts=2)
            with patch.object(module, "fetch_image", side_effect=fake_fetch):
                with self.assertRaises(SystemExit):
                    module.download(args)
                self.assertFalse(json.loads((root / "download_status.json").read_text())["complete"])
                args.max_attempts = None
                module.download(args)
                module.download(args)  # Completed resume must not change the selection.
            with (root / "metadata.csv").open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([r["sample_id"] for r in rows], ["1", "4", "5"])
            self.assertEqual([r["base_prompt_id"] for r in rows], ["0", "1", "2"])
            args.components = ROOT / "data/prompts/prompt_components_v2.json"
            module.prompts(args)
            prompts = json.loads((root / "prompts/prompts_v2.json").read_text())
            splits = json.loads((root / "prompts/prompt_splits_v2.json").read_text())
            self.assertEqual(len(prompts), 21)
            for model in ["SD1.4", "SD3.5", "FLUX.2_klein_9B"]:
                generator = module.load_module(model, ROOT / f"scripts/{model}_prompt_v2/generate_dataset.py")
                generator.validate_prompts(prompts)
                generator.validate_splits(splits, prompts)
            generated = root / "generated"
            generated.mkdir()
            generated_rows = [{**p, "seed": p["base_prompt_id"] + 1000, "model": "test-model",
                               "image_path": str(root / rows[p["base_prompt_id"]]["image_path"])}
                              for p in prompts]
            def write_generated(data):
                with (generated / "metadata.csv").open("w", newline="") as file:
                    writer = csv.DictWriter(file, fieldnames=list(generated_rows[0]))
                    writer.writeheader()
                    writer.writerows(data)
            write_generated(generated_rows)
            refs, groups = evaluator.validate_groups(root, generated, 1000)
            self.assertEqual(len(refs), 3)
            self.assertEqual(len(groups), 7)
            write_generated(generated_rows[:-1])
            with self.assertRaisesRegex(ValueError, "Incomplete group"):
                evaluator.validate_groups(root, generated, 1000)
            write_generated(generated_rows + [generated_rows[0]])
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                evaluator.validate_groups(root, generated, 1000)
            args.min_side = 2
            with self.assertRaises(ValueError):
                module.download(args)
            (root / rows[0]["image_path"]).write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                module.prompts(args)

    def test_download_decoding_and_size_checks(self):
        from unittest.mock import MagicMock
        image = Image.new("RGB", (8, 12), "red")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_content.side_effect = lambda _: iter([buffer.getvalue()])
        with patch("requests.get", return_value=response):
            info, png, error = module.fetch_image({"url": "https://example.com/image"}, 1, 10000, 8)
            self.assertIsNone(error)
            self.assertEqual((info["width"], info["height"]), (8, 12))
            self.assertEqual(hashlib.sha256(png).hexdigest(), info["sha256"])
            self.assertIn("min-side", module.fetch_image({"url": "https://example.com/image"}, 1, 10000, 9)[2])
            self.assertIn("byte limit", module.fetch_image({"url": "https://example.com/image"}, 1, 1, 8)[2])


if __name__ == "__main__":
    unittest.main()
