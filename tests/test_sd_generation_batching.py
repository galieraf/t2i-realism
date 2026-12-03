"""Exercise dataset bookkeeping with fake pipelines; no GPU or weights required."""

import contextlib
import csv
import importlib.util
import io
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = [
    ("SD1.4_prompt_v2", "StableDiffusionPipeline", "float16", 50, 7.5),
    ("SD3.5_prompt_v2", "StableDiffusion3Pipeline", "bfloat16", 40, 4.5),
    ("FLUX.2_klein_9B_prompt_v2", "Flux2KleinPipeline", "bfloat16", 4, 1.0),
]
# IDs deliberately differ from list positions; modifiers share base prompt seeds.
PROMPTS = [
    dict(prompt_id=pid, base_prompt_id=base, modifier_name="test",
         modifier_text="", base_prompt="base", prompt=str(pid))
    for pid, base in [(10, 3), (21, 3), (35, 8), (44, 8), (59, 12)]
]


class Generator:
    def __init__(self, device):
        self.device = device

    def manual_seed(self, seed):
        self.seed = seed
        return self


class Harness:
    def __init__(self, root, config):
        folder, pipeline_name, self.dtype, self.steps, self.guidance = config
        path = ROOT / "generation" / folder / "generate_dataset.py"
        spec = importlib.util.spec_from_file_location(folder, path)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        self.root = root
        self.calls = []
        self.pipe = Mock(side_effect=self.generate)
        self.pipe.to.return_value = self.pipe
        self.factory = Mock()
        self.factory.from_pretrained.return_value = self.pipe
        self.modules = {
            "torch": SimpleNamespace(
                Generator=Generator, float16="float16", bfloat16="bfloat16",
                cuda=SimpleNamespace(synchronize=Mock()),
            ),
            "diffusers": SimpleNamespace(**{pipeline_name: self.factory}),
        }
        (root / "prompts.json").write_text(json.dumps(PROMPTS))
        (root / "splits.json").write_text(json.dumps({
            str(p["prompt_id"]): "train" if p["base_prompt_id"] == 3 else "test"
            for p in PROMPTS
        }))

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(images=[
            Image.new("RGB", (kwargs["width"], kwargs["height"]), (int(p), 0, 0))
            for p in kwargs["prompt"]
        ])

    def run(self, output, *extra):
        argv = ["generate_dataset.py", "--prompts", str(self.root / "prompts.json"),
                "--splits", str(self.root / "splits.json"), "--output-dir", str(output),
                "--width", "8", "--height", "8", *extra]
        log = io.StringIO()
        with patch.object(sys, "argv", argv), patch.dict(sys.modules, self.modules):
            with contextlib.redirect_stdout(log):
                self.module.main()
        return log.getvalue()

    @staticmethod
    def rows(output):
        with (output / "metadata.csv").open(newline="") as file:
            return list(csv.DictReader(file))


class BatchGenerationTests(unittest.TestCase):
    def test_seeds_outputs_and_parameters_across_batch_sizes(self):
        for config in CONFIGS:
            with self.subTest(model=config[0]), tempfile.TemporaryDirectory() as tmp:
                harness = Harness(Path(tmp), config)
                for size in (1, 2, 4, 8):
                    output = Path(tmp) / str(size)
                    harness.calls.clear()
                    log = harness.run(output, "--batch-size", str(size), "--seed-offset", "2000")
                    calls = harness.calls
                    self.assertEqual([len(c["prompt"]) for c in calls],
                                     [min(size, 5 - i) for i in range(0, 5, size)])
                    self.assertEqual([g.seed for c in calls for g in c["generator"]],
                                     [2003, 2003, 2008, 2008, 2012])
                    generators = [g for c in calls for g in c["generator"]]
                    self.assertEqual(len({id(g) for g in generators}), 5)
                    self.assertTrue(all(g.device == "cuda" for g in generators))
                    for call in calls:
                        self.assertEqual(call["num_inference_steps"], harness.steps)
                        self.assertEqual(call["guidance_scale"], harness.guidance)
                    harness.factory.from_pretrained.assert_called_with(
                        harness.module.MODEL_ID, torch_dtype=harness.dtype)
                    if config[1] == "Flux2KleinPipeline":
                        harness.pipe.enable_model_cpu_offload.assert_called_once()
                        harness.pipe.enable_model_cpu_offload.reset_mock()
                    else:
                        harness.pipe.to.assert_called_with("cuda")
                    rows = harness.rows(output)
                    self.assertEqual(len(rows), 5)
                    for row, prompt in zip(rows, PROMPTS):
                        seed = prompt["base_prompt_id"] + 2000
                        self.assertEqual(int(row["seed"]), seed)
                        self.assertEqual(row["image_path"],
                                         f'images/p{prompt["prompt_id"]:04d}_s{seed:04d}.png')
                        self.assertEqual(row["split"], "train" if seed == 2003 else "test")
                        with Image.open(output / row["image_path"]) as image:
                            self.assertEqual(image.getpixel((0, 0))[0], prompt["prompt_id"])
                    self.assertIn("Generated 5 images", log)
                    self.assertIn("average=", log)
                    self.assertIn("total including save/metadata=", log)

    def test_resume_recovers_metadata_and_only_batches_incomplete_images(self):
        for config in CONFIGS:
            with self.subTest(model=config[0]), tempfile.TemporaryDirectory() as tmp:
                harness = Harness(Path(tmp), config)
                output = Path(tmp) / "imageset"
                harness.run(output)
                rows = harness.rows(output)
                # Leave a complete PNG without metadata, and three invalid/missing PNGs.
                with (output / "metadata.csv").open("w", newline="") as file:
                    writer = csv.DictWriter(file, fieldnames=harness.module.FIELDNAMES)
                    writer.writeheader()
                    writer.writerows(rows[1:])
                (output / rows[1]["image_path"]).write_bytes(b"broken")
                Image.new("RGB", (4, 4)).save(output / rows[2]["image_path"])
                (output / rows[4]["image_path"]).unlink()
                harness.calls.clear()
                harness.run(output)
                self.assertEqual([c["prompt"] for c in harness.calls], [["21", "35"], ["59"]])
                self.assertEqual([g.seed for c in harness.calls for g in c["generator"]],
                                 [1003, 1008, 1012])
                self.assertEqual(sorted(harness.rows(output), key=lambda r: r["image_path"]), rows)
                harness.factory.from_pretrained.reset_mock()
                harness.calls.clear()
                log = harness.run(output)
                self.assertIn("Images to generate: 0; skipped: 5", log)
                harness.factory.from_pretrained.assert_not_called()
                self.assertEqual(harness.calls, [])
                # A new offset extends the same CSV without changing existing rows/images.
                original_bytes = {r["image_path"]: (output / r["image_path"]).read_bytes()
                                  for r in rows}
                harness.run(output, "--seed-offset", "2000")
                self.assertEqual(len(harness.rows(output)), 10)
                for name, content in original_bytes.items():
                    self.assertEqual((output / name).read_bytes(), content)
                for offset in (1000, 2000):
                    self.assertEqual(len(harness.module.load_existing_metadata_paths(
                        output / "metadata.csv", offset)), 5)
                    harness.calls.clear()
                    harness.run(output, "--seed-offset", str(offset))
                    self.assertEqual(harness.calls, [])

    def test_seed_lock_prevents_duplicate_run_and_releases_after_error(self):
        for config in CONFIGS:
            with self.subTest(model=config[0]), tempfile.TemporaryDirectory() as tmp:
                harness = Harness(Path(tmp), config)
                with harness.module.seed_offset_lock(Path(tmp), 2000):
                    with self.assertRaisesRegex(RuntimeError, "already using"):
                        with harness.module.seed_offset_lock(Path(tmp), 2000):
                            self.fail("Duplicate offset acquired the lock")
                    with harness.module.seed_offset_lock(Path(tmp), 3000):
                        pass
                with self.assertRaisesRegex(RuntimeError, "simulated failure"):
                    with harness.module.seed_offset_lock(Path(tmp), 2000):
                        raise RuntimeError("simulated failure")
                with harness.module.seed_offset_lock(Path(tmp), 2000):
                    pass

    def test_concurrent_offsets_share_metadata(self):
        # Use the project filesystem (NFS on the cluster), not just local /tmp.
        context = multiprocessing.get_context("fork")
        for config, existing in [(c, e) for c in CONFIGS for e in (False, True)]:
            with self.subTest(model=config[0], existing=existing), tempfile.TemporaryDirectory(dir=ROOT) as tmp:
                root = Path(tmp)
                output = root / "shared"
                parent = Harness(root, config)
                if existing:
                    parent.run(output)  # Preserve an existing dataset with offset 1000.
                original_rows = parent.rows(output) if existing else []
                original_bytes = {r["image_path"]: (output / r["image_path"]).read_bytes()
                                  for r in original_rows}
                gate_read, gate_write = os.pipe()
                processes = []
                try:
                    for offset in (2000, 3000, 4000, 5000):
                        inputs = root / str(offset)
                        inputs.mkdir()
                        process = context.Process(target=generate_offset_worker,
                                                  args=(inputs, config, output, offset, gate_read))
                        process.start()
                        processes.append(process)
                    os.write(gate_write, b"go!!")
                    for process in processes:
                        process.join(timeout=30)
                        self.assertEqual(process.exitcode, 0)
                finally:
                    os.close(gate_read)
                    os.close(gate_write)
                    for process in processes:
                        if process.is_alive():
                            process.terminate()
                            process.join(timeout=5)
                rows = parent.rows(output)
                expected_count = 25 if existing else 20
                self.assertEqual(len(rows), expected_count)
                self.assertEqual(len({row["image_path"] for row in rows}), expected_count)
                offsets = (1000, 2000, 3000, 4000, 5000) if existing else (2000, 3000, 4000, 5000)
                for offset in offsets:
                    self.assertEqual(len(parent.module.load_existing_metadata_paths(
                        output / "metadata.csv", offset)), 5)
                for name, content in original_bytes.items():
                    self.assertEqual((output / name).read_bytes(), content)
                parent.calls.clear()
                for offset in (2000, 3000, 4000, 5000):
                    parent.run(output, "--seed-offset", str(offset))
                self.assertEqual(parent.calls, [])
                self.assertEqual(parent.rows(output), rows)

    def test_metadata_rejects_inconsistent_paths_and_negative_offsets(self):
        for config in CONFIGS:
            with self.subTest(model=config[0]), tempfile.TemporaryDirectory() as tmp:
                harness = Harness(Path(tmp), config)
                output = Path(tmp) / "dataset"
                harness.run(output)
                rows = harness.rows(output)
                for changes in ({"image_path": "images/wrong.png"}, {"base_prompt_id": "9999"}):
                    invalid = dict(rows[0], **changes)
                    with (output / "metadata.csv").open("w", newline="") as file:
                        writer = csv.DictWriter(file, fieldnames=harness.module.FIELDNAMES)
                        writer.writeheader()
                        writer.writerow(invalid)
                    with self.assertRaisesRegex(ValueError, "Inconsistent image path or seed"):
                        harness.module.load_existing_metadata_paths(output / "metadata.csv", 2000)

    def test_validation_limit_and_pipeline_failure(self):
        for config in CONFIGS:
            with self.subTest(model=config[0]), tempfile.TemporaryDirectory() as tmp:
                harness = Harness(Path(tmp), config)
                output = Path(tmp) / "limited"
                for size in ("0", "-1"):
                    with self.assertRaisesRegex(ValueError, "--batch-size"):
                        harness.run(output, "--batch-size", size)
                harness.run(output, "--limit-prompts", "3")
                self.assertEqual([len(c["prompt"]) for c in harness.calls], [2, 1])
                failed = Path(tmp) / "failed"
                harness.pipe.side_effect = RuntimeError("simulated inference failure")
                with self.assertRaisesRegex(RuntimeError, "simulated inference failure"):
                    harness.run(failed)
                self.assertFalse((failed / "metadata.csv").exists())
                self.assertEqual(list((failed / "images").iterdir()), [])


def generate_offset_worker(inputs, config, output, offset, gate):
    harness = Harness(inputs, config)
    os.read(gate, 1)
    harness.run(output, "--seed-offset", str(offset), "--batch-size", "2")


if __name__ == "__main__":
    unittest.main()
