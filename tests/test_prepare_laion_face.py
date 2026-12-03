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
import warnings
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prepare_laion_face", ROOT / "experiments/laion_face/prepare_laion_face.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
sys.modules["prepare_laion_face"] = module
evaluator = module.load_module("evaluate_laion_face_fid", ROOT / "experiments/laion_face/evaluate_laion_face_fid.py")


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
            image = Image.new("RGB", (512, 512), (color, 0, 0))
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            png = buffer.getvalue()
            sha = hashlib.sha256(png).hexdigest()
            return {"width": 512, "height": 512, "sha256": sha,
                    "source_sha256": sha, "pixel_sha256": str(color)}, png, None

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            module.atomic_json(root / "candidates.json", [
                {"sample_id": i, "url": f"https://example.com/{i}", "caption": f"caption {i}",
                 "nsfw": None, "license": None} for i in range(1, 7)
            ])
            args = argparse.Namespace(output_dir=root, count=3, workers=2, timeout=1,
                                      max_mb=1, min_side=512, max_attempts=2)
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
            self.assertTrue(all(r["status"] == "ok" for r in rows))
            args.components = ROOT / "data/prompts/prompt_components_v2.json"
            module.prompts(args)
            prompts = json.loads((root / "prompts/prompts_v2.json").read_text())
            splits = json.loads((root / "prompts/prompt_splits_v2.json").read_text())
            self.assertEqual(len(prompts), 21)
            for model in ["SD1.4", "SD3.5", "FLUX.2_klein_9B"]:
                generator = module.load_module(model, ROOT / f"generation/{model}_prompt_v2/generate_dataset.py")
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
            args.min_side = 1024
            with self.assertRaises(ValueError):
                module.download(args)
            (root / rows[0]["image_path"]).write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                module.prompts(args)

    def test_download_decoding_and_size_checks(self):
        from unittest.mock import MagicMock
        image = Image.new("RGB", (512, 600), "red")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_content.side_effect = lambda _: iter([buffer.getvalue()])
        with patch("requests.get", return_value=response):
            info, png, error = module.fetch_image({"url": "https://example.com/image"}, 1, 10000, 512)
            self.assertIsNone(error)
            self.assertEqual((info["width"], info["height"]), (512, 600))
            self.assertEqual(hashlib.sha256(png).hexdigest(), info["sha256"])
            self.assertIn("min-side", module.fetch_image({"url": "https://example.com/image"}, 1, 10000, 513)[2])
            self.assertIn("byte limit", module.fetch_image({"url": "https://example.com/image"}, 1, 1, 512)[2])

    def test_resolution_rejections_and_original_captions_are_recorded(self):
        from unittest.mock import MagicMock
        payloads = {}
        for sid, size in [(1, (511, 512)), (2, (512, 511)), (4, (512, 512))]:
            buffer = io.BytesIO()
            Image.new("RGB", size, "red").save(buffer, format="PNG")
            payloads[sid] = buffer.getvalue()
        # One unrecognizable file and one image whose header is readable but pixels are truncated.
        payloads[3] = b"not an image"
        buffer = io.BytesIO()
        Image.new("RGB", (512, 512), "red").save(buffer, format="JPEG")
        payloads[5] = buffer.getvalue()[:1000]
        # Decodable PNG pixels with a damaged chunk checksum must also be rejected.
        damaged = bytearray(payloads[4])
        idat = damaged.index(b"IDAT")
        crc_position = idat + 4 + int.from_bytes(damaged[idat - 4:idat], "big")
        damaged[crc_position] ^= 1
        payloads[6] = bytes(damaged)

        def response_for(url, **kwargs):
            response = MagicMock()
            response.__enter__.return_value = response
            response.iter_content.return_value = iter([payloads[int(url.rsplit("/", 1)[1])]])
            return response

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            caption = '  Original café caption, "quoted"\nsecond line  '
            module.atomic_json(root / "candidates.json", [
                {"sample_id": sid, "url": f"https://example.com/{sid}", "caption": caption,
                 "nsfw": None, "license": None} for sid in (1, 2, 3, 5, 6, 4)
            ])
            args = argparse.Namespace(output_dir=root, count=1, workers=2, timeout=1,
                                      max_mb=1, min_side=512, max_attempts=None)
            with patch("requests.get", side_effect=response_for):
                module.download(args)
            with (root / "metadata.csv").open(newline="", encoding="utf-8") as file:
                records = list(csv.DictReader(file))
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["caption"], caption)
            self.assertEqual(records[0]["image_path"], "images/4.png")
            self.assertEqual(records[0]["status"], "ok")
            self.assertEqual((records[0]["width"], records[0]["height"]), ("512", "512"))
            failures = [json.loads(line) for line in (root / "failures.jsonl").read_text().splitlines()]
            self.assertEqual(len(failures), 5)
            self.assertEqual((failures[0]["width"], failures[0]["height"]), (511, 512))
            self.assertEqual((failures[1]["width"], failures[1]["height"]), (512, 511))
            self.assertIsNone(failures[2]["width"])
            self.assertEqual((failures[3]["width"], failures[3]["height"]), (512, 512))
            self.assertEqual((failures[4]["width"], failures[4]["height"]), (512, 512))
            self.assertTrue(all(r["caption"] == caption and r["status"] == "failed" and r["error"]
                                for r in failures))
            self.assertEqual([p.name for p in (root / "images").iterdir()], ["4.png"])
            candidate_hash = module.sha256_file(root / "candidates.json")
            (root / "config.json").write_text("keep")
            # Exercise the public --clean command against a completed prior run.
            with patch.object(sys, "argv", ["prepare_laion_face.py", "download", "--clean",
                                            "--output-dir", str(root), "--count", "1"]):
                with patch("requests.get", side_effect=response_for):
                    module.main()
            self.assertEqual(module.sha256_file(root / "candidates.json"), candidate_hash)
            self.assertEqual((root / "config.json").read_text(), "keep")
            self.assertTrue(json.loads((root / "download_status.json").read_text())["complete"])

    def test_pixel_limit_is_checked_before_decoding_even_when_warnings_are_ignored(self):
        from unittest.mock import MagicMock
        buffer = io.BytesIO()
        Image.new("RGB", (512, 512), "red").save(buffer, format="PNG")
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_content.return_value = iter([buffer.getvalue()])
        with patch("requests.get", return_value=response), patch.object(Image, "MAX_IMAGE_PIXELS", 200000):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                with patch.object(Image.Image, "load", side_effect=AssertionError("must not decode pixels")):
                    info, png, error = module.fetch_image({"url": "https://example.com/image"}, 1, 10000, 512)
        self.assertEqual(info, {"width": 512, "height": 512})
        self.assertIsNone(png)
        self.assertIn("decoder pixel limit", error)

    def test_decoder_overflow_is_an_image_rejection(self):
        from unittest.mock import MagicMock
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_content.return_value = iter([b"image payload"])
        with patch("requests.get", return_value=response), patch.object(Image, "open", side_effect=OverflowError("image too large")):
            info, png, error = module.fetch_image({"url": "https://example.com/image"}, 1, 10000, 512)
        self.assertIsNone(png)
        self.assertIsNone(info["width"])
        self.assertIn("OverflowError: image too large", error)

    def test_clean_preserves_unrelated_files_and_optional_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            (root / "prompts").mkdir()
            generated = ["images/123.png", "images/456.png.tmp", "metadata.csv", "download.sqlite3",
                         "download.sqlite3-journal", "selection_config.json", "download_status.json.tmp",
                         "run_error.json", "run_error.json.tmp",
                         "prompts/components.json", "prompts/base_prompts.json.tmp"]
            retained = ["candidates.json", "candidate_records.jsonl", "source.json"]
            unrelated = ["config.json", "source.py", "images/notes.txt", "prompts/custom.json", ".prepare.lock"]
            for name in generated + retained + unrelated:
                (root / name).write_text(name)
            module.clean_output(root, keep_candidates=True)
            self.assertTrue(all(not (root / name).exists() for name in generated))
            self.assertTrue(all((root / name).read_text() == name for name in retained + unrelated))
            module.clean_output(root)
            self.assertTrue(all(not (root / name).exists() for name in retained))
            self.assertTrue(all((root / name).read_text() == name for name in unrelated))

    def test_clean_refuses_symlinked_image_directory_before_deleting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            external = root / "external"
            external.mkdir()
            (external / "123.png").write_bytes(b"keep")
            (root / "images").symlink_to(external, target_is_directory=True)
            (root / "metadata.csv").write_text("keep")
            with self.assertRaisesRegex(ValueError, "Refusing to clean"):
                module.clean_output(root)
            self.assertEqual((external / "123.png").read_bytes(), b"keep")
            self.assertEqual((root / "metadata.csv").read_text(), "keep")

    def test_cli_defaults_and_minimum_resolution(self):
        with patch.object(sys, "argv", ["prepare_laion_face.py", "download"]):
            args = module.parse_args()
        self.assertEqual(args.min_side, 512)
        self.assertFalse(args.clean)
        self.assertIsNone(args.face_model)
        self.assertEqual(args.face_device, "cpu")
        with patch.object(sys, "argv", ["prepare_laion_face.py", "download", "--min-side", "511"]):
            with self.assertRaises(SystemExit):
                module.parse_args()

    def test_face_boxes_use_saved_image_coordinates_and_clipped_area(self):
        import numpy as np
        from unittest.mock import MagicMock
        buffer = io.BytesIO()
        Image.new("RGB", (512, 1024), (255, 0, 0)).save(buffer, format="PNG")
        detector = MagicMock()
        detector.detect.return_value = (np.array([
            [-20, 100, 128, 612, 0.9], [256, 0, 600, 256, 0.8], [600, 0, 700, 100, 0.7]
        ]), None)
        info = module.detect_faces(detector, buffer.getvalue())
        self.assertEqual(info["face_count"], 2)
        self.assertEqual(info["faces"][0]["bbox_xyxy"], [0, 100, 128, 612])
        self.assertEqual(info["faces"][1]["bbox_normalized"], [0.5, 0, 1, 0.25])
        self.assertAlmostEqual(info["max_face_area_ratio"], 0.125)
        self.assertEqual(detector.detect.call_args.args[0][0, 0].tolist(), [0, 0, 255])

    def test_face_filter_metadata_resume_and_runtime_failure(self):
        import numpy as np
        import sqlite3
        from unittest.mock import MagicMock

        def fake_fetch(row, *args):
            buffer = io.BytesIO()
            Image.new("RGB", (512, 512), (row["sample_id"], 0, 0)).save(buffer, format="PNG")
            png = buffer.getvalue()
            sha = hashlib.sha256(png).hexdigest()
            return {"width": 512, "height": 512, "sha256": sha,
                    "source_sha256": sha, "pixel_sha256": str(row["sample_id"])}, png, None

        detected = (np.array([[0, 0, 256, 256, 0.9]]), np.array([[[10, 20]] * 5]))
        detector = MagicMock()
        config = {"detector": "SCRFD", "model_sha256": "fake-model", "threshold": 0.5}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            caption = " Original caption\nwith whitespace "
            module.atomic_json(root / "candidates.json", [
                {"sample_id": sid, "url": f"https://example.com/{sid}", "caption": caption,
                 "nsfw": None, "license": None} for sid in (1, 2, 3)
            ])
            args = argparse.Namespace(output_dir=root, count=1, workers=2, timeout=1,
                                      max_mb=1, min_side=512, max_attempts=None)
            with patch.object(module, "load_face_detector", return_value=(detector, config)):
                with patch.object(module, "fetch_image", side_effect=fake_fetch):
                    detector.detect.side_effect = [(np.empty((0, 5)), None), detected]
                    module.download(args)
                    record = json.loads((root / "metadata.jsonl").read_text())
                    self.assertEqual(record["sample_id"], 2)
                    self.assertEqual(record["caption"], caption)
                    self.assertEqual(record["face_count"], 1)
                    self.assertEqual(record["max_face_area_ratio"], 0.25)
                    self.assertEqual(record["faces"][0]["landmarks"], [[10, 20]] * 5)
                    with (root / "metadata.csv").open(newline="") as file:
                        csv_record = next(csv.DictReader(file))
                    self.assertEqual(json.loads(csv_record["faces"]), record["faces"])
                    failure = json.loads((root / "failures.jsonl").read_text())
                    self.assertEqual(failure["error"], "no_face_detected")
                    self.assertEqual(failure["face_count"], 0)
                    self.assertFalse((root / "images/1.png").exists())
                    args.count = 2
                    detector.detect.side_effect = RuntimeError("inference unavailable")
                    with self.assertRaisesRegex(RuntimeError, "inference unavailable"):
                        module.download(args)
                    with sqlite3.connect(root / "download.sqlite3") as connection:
                        self.assertEqual(connection.execute("SELECT COUNT(*) FROM attempts").fetchone()[0], 2)
                    detector.detect.side_effect = None
                    detector.detect.return_value = detected
                    module.download(args)
                    self.assertTrue(json.loads((root / "download_status.json").read_text())["complete"])
            with patch.object(module, "load_face_detector", return_value=(detector, {**config, "threshold": 0.6})):
                with self.assertRaisesRegex(ValueError, "Selection settings changed"):
                    module.download(args)

    def test_missing_face_model_does_not_clean_existing_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            (root / "images/1.png").write_bytes(b"keep")
            (root / "metadata.csv").write_text("keep")
            with patch.object(sys, "argv", ["prepare_laion_face.py", "download", "--clean",
                                            "--output-dir", str(root), "--face-model", str(root / "missing.onnx")]):
                with self.assertRaisesRegex(ValueError, "ONNX model does not exist"):
                    module.main()
            self.assertEqual((root / "images/1.png").read_bytes(), b"keep")
            self.assertEqual((root / "metadata.csv").read_text(), "keep")

    def test_image_preparation_failure_is_recorded_and_download_continues(self):
        import cv2
        from unittest.mock import MagicMock

        def fake_fetch(row, *args):
            buffer = io.BytesIO()
            Image.new("RGB", (512, 512), (row["sample_id"], 0, 0)).save(buffer, format="PNG")
            png = buffer.getvalue()
            sha = hashlib.sha256(png).hexdigest()
            return {"width": 512, "height": 512, "sha256": sha,
                    "source_sha256": sha, "pixel_sha256": str(row["sample_id"])}, png, None

        detector = MagicMock()
        detector.detect.side_effect = [cv2.error("bad image dimensions"),
                                       (np.array([[0, 0, 256, 256, 0.9]]), None)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            module.atomic_json(root / "candidates.json", [
                {"sample_id": sid, "url": f"https://example.com/{sid}", "caption": f"caption {sid}",
                 "nsfw": None, "license": None} for sid in (1, 2)
            ])
            args = argparse.Namespace(output_dir=root, count=1, workers=2, timeout=1,
                                      max_mb=1, min_side=512, max_attempts=None)
            with patch.object(module, "fetch_image", side_effect=fake_fetch):
                module.download(args, face_setup=(detector, {"detector": "SCRFD"}))
            failure = json.loads((root / "failures.jsonl").read_text())
            self.assertTrue(failure["error"].startswith("face_processing_error:"))
            self.assertEqual(failure["caption"], "caption 1")
            self.assertEqual((failure["width"], failure["height"]), (512, 512))
            self.assertEqual(json.loads((root / "metadata.jsonl").read_text())["sample_id"], 2)
            self.assertFalse((root / "images/1.png").exists())
            self.assertTrue(json.loads((root / "download_status.json").read_text())["complete"])

    def test_fatal_error_is_saved_and_still_propagates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "metadata.csv").write_text("keep")
            with patch.object(sys, "argv", ["prepare_laion_face.py", "download", "--output-dir", str(root)]):
                with patch.object(module, "download", side_effect=RuntimeError("inference unavailable")):
                    with self.assertRaisesRegex(RuntimeError, "inference unavailable"):
                        module.main()
            error = json.loads((root / "run_error.json").read_text())
            self.assertEqual(error["command"], "download")
            self.assertEqual(error["error_type"], "RuntimeError")
            self.assertIn("RuntimeError: inference unavailable", error["traceback"])
            self.assertEqual((root / "metadata.csv").read_text(), "keep")

    def test_cuda_detector_selects_gpu_preloads_torch_and_warms_up(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "scrfd.onnx"
            model.write_bytes(b"mock weights")
            session = MagicMock()
            session.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            ort = SimpleNamespace(__version__="1.20.2", InferenceSession=MagicMock(return_value=session),
                                  SessionOptions=SimpleNamespace,
                                  get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
            torch = SimpleNamespace(cuda=SimpleNamespace(is_available=MagicMock(return_value=True)))
            detector = MagicMock(input_size=(640, 640), nms_thresh=0.4)
            factory = MagicMock(return_value=detector)
            args = argparse.Namespace(face_model=model, face_device="cuda", face_input_size=640, face_threshold=0.5)
            with patch.dict(sys.modules, {"onnxruntime": ort, "torch": torch,
                                         "insightface.model_zoo.scrfd": SimpleNamespace(SCRFD=factory)}):
                with patch("importlib.metadata.version", return_value="test"):
                    actual, config = module.load_face_detector(args)
            self.assertIs(actual, detector)
            self.assertEqual(config["provider"], "CUDAExecutionProvider")
            self.assertEqual(ort.InferenceSession.call_args.kwargs["providers"][0],
                             ("CUDAExecutionProvider", {"device_id": 0}))
            options = ort.InferenceSession.call_args.kwargs["sess_options"]
            self.assertEqual(options.intra_op_num_threads, 1)
            self.assertEqual(options.inter_op_num_threads, 1)
            torch.cuda.is_available.assert_called_once()
            detector.prepare.assert_called_once_with(ctx_id=0, input_size=(640, 640), det_thresh=0.5)
            session.disable_fallback.assert_called_once()
            self.assertEqual(detector.detect.call_args.args[0].shape, (640, 640, 3))

    def test_cuda_preflight_failure_does_not_clean_existing_data(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        for available, active, gpu, kernel_error, message in [
            (["CPUExecutionProvider"], ["CPUExecutionProvider"], True, None, "no CUDA provider"),
            (["CUDAExecutionProvider"], ["CPUExecutionProvider"], True, None, "refusing CPU fallback"),
            (["CUDAExecutionProvider"], ["CUDAExecutionProvider"], False, None, "No CUDA GPU"),
            (["CUDAExecutionProvider"], ["CUDAExecutionProvider"], True, RuntimeError("kernel failure"), "kernel failure"),
        ]:
            with self.subTest(message=message), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "images").mkdir()
                (root / "images/1.png").write_bytes(b"keep")
                (root / "metadata.csv").write_text("keep")
                model = root / "scrfd.onnx"
                model.write_bytes(b"mock weights")
                session = MagicMock()
                session.get_providers.return_value = active
                ort = SimpleNamespace(__version__="test", InferenceSession=lambda *a, **k: session,
                                      SessionOptions=SimpleNamespace,
                                      get_available_providers=lambda: available)
                torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: gpu))
                detector = MagicMock(input_size=(640, 640))
                detector.detect.side_effect = kernel_error
                with patch.object(module, "ensure_cuda_library_path"), patch.dict(sys.modules, {"onnxruntime": ort, "torch": torch,
                                             "insightface.model_zoo.scrfd": SimpleNamespace(SCRFD=lambda **k: detector)}):
                    with patch.object(sys, "argv", ["prepare_laion_face.py", "download", "--clean",
                                                    "--output-dir", str(root), "--face-model", str(model),
                                                    "--face-device", "cuda"]):
                        with self.assertRaisesRegex(RuntimeError, message):
                            module.main()
                self.assertEqual((root / "images/1.png").read_bytes(), b"keep")
                self.assertEqual((root / "metadata.csv").read_text(), "keep")

    def test_cuda_library_path_restart_preserves_arguments_and_does_not_loop(self):
        from unittest.mock import MagicMock
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cudnn = root / "nvidia/cudnn/lib"
            torch_lib = root / "torch/lib"
            cudnn.mkdir(parents=True)
            torch_lib.mkdir(parents=True)
            argv = ["experiments/laion_face/prepare_laion_face.py", "download", "--face-device", "cuda"]
            execute = MagicMock()
            with patch.object(sys, "path", [str(root)]), patch.object(sys, "argv", argv):
                with patch.dict(module.os.environ, {"LD_LIBRARY_PATH": "/system/lib", "PRESERVE": "yes"}, clear=True):
                    with patch.object(module.os, "execve", execute):
                        module.ensure_cuda_library_path()
                        execute.assert_called_once()
                        executable, arguments, environment = execute.call_args.args
                        self.assertEqual(executable, sys.executable)
                        self.assertEqual(arguments, [sys.executable, *argv])
                        self.assertEqual(environment["PRESERVE"], "yes")
                        self.assertEqual(environment["LD_LIBRARY_PATH"], f"{cudnn}:{torch_lib}:/system/lib")
                        execute.reset_mock()
                        with patch.dict(module.os.environ, environment, clear=True):
                            module.ensure_cuda_library_path()
                        execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
