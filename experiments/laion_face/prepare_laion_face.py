"""Download a reproducible captioned LAION-Face subset, then export v2 prompts.

The only LAION-Face source is the official FacePerceiver ID checkpoint. URLs
and captions are recovered from the original LAION-400M metadata parts named
by the official repository's ``convert_parquet.py`` instructions.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import hashlib
import heapq
import importlib.util
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
import traceback
import warnings

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL = "FacePerceiver/laion-face"
OFFICIAL_REVISION = "main"
LAION_META_BASE = "https://the-eye.eu/public/AI/cah/laion400m-met-release/laion400m-meta"
LAION_META_TEMPLATE = "part-{part:05d}-5b54c5d5-bbcf-484d-a2ce-0d6f73df1a36-c000.snappy.parquet"
LAION_DEPLOY_BASE = "https://deploy.laion.ai/8f83b608504d46bb81708ec86e912220/dataset"
LAION_DEPLOY_TEMPLATE = "part-{part:05d}-5b54c5d5-bbcf-484d-a2ce-0d6f73df1a36-c000.snappy.parquet"
LAION_DEPLOY_SHARDS = 32


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean_output(output, keep_candidates=False):
    """Remove recognized generated files only; call while holding .prepare.lock."""
    if output.is_symlink():
        raise ValueError("Refusing to clean a symlinked output directory.")
    names = ["metadata.csv", "metadata.jsonl", "failures.jsonl", "download_status.json", "run_error.json",
             "selection_config.json", "download.sqlite3", "download.sqlite3-journal",
             "download.sqlite3-wal", "download.sqlite3-shm"]
    if not keep_candidates:
        names += ["candidates.json", "candidate_records.jsonl", "source.json"]
    paths = [output / name for name in names]
    paths += [output / (name + ".tmp") for name in names]
    images, prompts_dir = output / "images", output / "prompts"
    for directory in (images, prompts_dir):
        if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
            raise ValueError(f"Refusing to clean unexpected output directory: {directory}")
    if images.exists():
        paths += [path for path in images.iterdir()
                  if path.name.removesuffix(".tmp").endswith(".png")
                  and path.name.removesuffix(".tmp").removesuffix(".png").isascii()
                  and path.name.removesuffix(".tmp").removesuffix(".png").isdigit()]
    for name in ("base_prompts.json", "prompts_v2.json", "prompt_splits_v2.json", "components.json"):
        paths += [prompts_dir / name, prompts_dir / (name + ".tmp")]
    # Validate the whole list before removing anything; never recursively delete.
    for path in paths:
        if path.exists() and not path.is_file() and not path.is_symlink():
            raise ValueError(f"Refusing to remove unexpected generated-file path: {path}")
    removed = 0
    for path in paths:
        if path.exists() or path.is_symlink():
            path.unlink()
            removed += 1
    for directory in (images, prompts_dir):
        if directory.exists() and not any(directory.iterdir()):
            directory.rmdir()
    print(f"Cleaned {removed} generated files from {output}; unrelated files and caches retained.", flush=True)


def metadata(args):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    import torch

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if (output / "candidates.json").exists():
        raise ValueError("Candidates already exist; use download, or a new output directory.")
    cache = str(args.cache_dir)
    ids_path = args.face_ids or Path(hf_hub_download(
        OFFICIAL, "laion_face_ids.pth", repo_type="dataset",
        revision=OFFICIAL_REVISION, cache_dir=cache,
    ))
    # Never execute arbitrary pickle globals from a downloaded checkpoint.
    all_ids = torch.load(ids_path, map_location="cpu", weights_only=True)
    face_ids = {int(x) for x in all_ids[args.shard]}
    heap = []
    eligible = 0
    if args.parquet:
        parquet_paths = [args.parquet]
    else:
        deploy_metadata(args, all_ids, ids_path, output, pq)
        return
    del all_ids
    metadata_hashes = []
    for parquet_path in parquet_paths:
        parquet = pq.ParquetFile(parquet_path)
        required = {"SAMPLE_ID", "URL", "TEXT"}
        if not required.issubset(parquet.schema_arrow.names):
            raise ValueError(f"Missing columns in {parquet_path}: {required - set(parquet.schema_arrow.names)}")
        metadata_hashes.append({"path": str(Path(parquet_path).resolve()), "sha256": sha256_file(parquet_path)})
        columns = [c for c in ("SAMPLE_ID", "URL", "TEXT", "NSFW", "LICENSE")
                   if c in parquet.schema_arrow.names]
        for batch in parquet.iter_batches(batch_size=16384, columns=columns):
          for row in batch.to_pylist():
            sid = int(row["SAMPLE_ID"])
            caption, url = row["TEXT"], row["URL"]
            if (sid not in face_ids or not isinstance(caption, str) or not caption.strip()
                    or not isinstance(url, str) or not url.startswith(("https://", "http://"))):
                continue
            eligible += 1
            priority = int.from_bytes(hashlib.sha256(f"{args.seed}:{sid}".encode()).digest(), "big")
            item = {"sample_id": sid, "url": url, "caption": caption,
                    "nsfw": row.get("NSFW"), "license": row.get("LICENSE")}
            # The row number also disambiguates repeated IDs without comparing dicts.
            entry = (-priority, -eligible, item)
            if len(heap) < args.candidates:
                heapq.heappush(heap, entry)
            elif entry[:2] > heap[0][:2]:
                heapq.heapreplace(heap, entry)
    candidates = [entry[2] for entry in sorted(heap, key=lambda x: (-x[0], -x[1]))]
    if not candidates:
        raise ValueError("No matching official face IDs with captions and HTTP(S) URLs.")
    atomic_json(output / "source.json", {
        "sampling_scope": f"official LAION-Face ID split {args.shard}; not the full 50M image corpus",
        "metadata_source": "original LAION-400M metadata from the official FacePerceiver README",
        "metadata_base_url": LAION_META_BASE if not args.parquet else None,
        "metadata_parts": metadata_hashes,
        "face_ids_repo": OFFICIAL if not args.face_ids else None,
        "face_ids_revision": OFFICIAL_REVISION if not args.face_ids else None,
        "face_ids_sha256": sha256_file(ids_path),
        "seed": args.seed, "eligible_rows": eligible,
        "candidate_count": len(candidates),
        "selection": "lowest SHA256(seed:SAMPLE_ID), ordered by that hash",
        "caption_source": "original metadata TEXT; no recaptioning",
    })
    atomic_json(output / "candidates.json", candidates)
    print(f"Verified {eligible:,} eligible rows; saved {len(candidates):,} candidates.", flush=True)


def deploy_metadata(args, all_ids, ids_path, output, pq):
    """Stream official LAION deployment shards one at a time and retain candidates."""
    import requests
    candidate_log = output / "candidate_records.jsonl"
    if candidate_log.exists():
        raise ValueError("Candidate log already exists; use download or a new output directory.")
    metadata_dir = Path(args.metadata_dir)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    heap = []
    eligible = 0
    matching = 0
    columns_required = {"SAMPLE_ID", "URL", "TEXT"}
    with candidate_log.open("w", encoding="utf-8") as log:
        for shard in range(LAION_DEPLOY_SHARDS):
            path = metadata_dir / LAION_DEPLOY_TEMPLATE.format(part=shard)
            download_official_deploy_shard(path, shard)
            parquet = pq.ParquetFile(path)
            names = set(parquet.schema_arrow.names)
            if shard == 0:
                print(f"metadata_0.parquet schema: {parquet.schema_arrow}", flush=True)
                print(f"metadata_0.parquet rows: {parquet.metadata.num_rows:,}", flush=True)
                if not columns_required.issubset(names):
                    raise ValueError(f"metadata_0.parquet missing columns: {columns_required - names}")
            if not columns_required.issubset(names):
                raise ValueError(f"metadata_{shard}.parquet missing columns: {columns_required - names}")
            face_ids = {int(x) for x in all_ids[shard]}
            examples = []
            shard_matching = 0
            for batch in parquet.iter_batches(batch_size=16384, columns=["SAMPLE_ID", "URL", "TEXT"]):
                for row in batch.to_pylist():
                    if row["SAMPLE_ID"] is None:
                        continue
                    sid = int(row["SAMPLE_ID"])
                    if sid not in face_ids:
                        continue
                    matching += 1
                    shard_matching += 1
                    if shard == 0 and len(examples) < 5:
                        examples.append({"SAMPLE_ID": sid, "URL": row["URL"], "TEXT": row["TEXT"]})
                    record = {"sample_id": sid, "url": row["URL"], "caption": row["TEXT"]}
                    if shard == 0:
                        eligible += 1
                    if (isinstance(row["URL"], str) and row["URL"].startswith(("http://", "https://"))
                            and isinstance(row["TEXT"], str) and row["TEXT"].strip()):
                        priority = int.from_bytes(hashlib.sha256(
                            f"{args.seed}:{sid}:{row['URL']}".encode()).digest(), "big")
                        item = {**record, "nsfw": None, "license": None}
                        entry = (-priority, -matching, item)
                        if len(heap) < args.candidates:
                            heapq.heappush(heap, entry)
                        elif entry[:2] > heap[0][:2]:
                            heapq.heapreplace(heap, entry)
            if shard == 0:
                print(f"part 0 FacePerceiver IDs: {len(face_ids):,}", flush=True)
                print(f"part 0 matching SAMPLE_IDs: {shard_matching:,}", flush=True)
                print("part 0 example matches:", json.dumps(examples, ensure_ascii=False), flush=True)
            path.unlink()
            print(f"processed metadata shard {shard + 1}/{LAION_DEPLOY_SHARDS}; matching records {matching:,}", flush=True)
    candidates = [entry[2] for entry in sorted(heap, key=lambda x: (-x[0], -x[1]))]
    if not candidates:
        raise ValueError("No official LAION-Face IDs were found in deployment metadata.")
    atomic_json(output / "source.json", {
        "sampling_scope": "official FacePerceiver IDs matched against original LAION-400M deployment metadata",
        "metadata_source": LAION_DEPLOY_BASE,
        "metadata_shards_processed": LAION_DEPLOY_SHARDS,
        "metadata_shards_on_disk": 1,
        "face_ids_repo": OFFICIAL if not args.face_ids else None,
        "face_ids_revision": OFFICIAL_REVISION if not args.face_ids else None,
        "face_ids_sha256": sha256_file(ids_path),
        "seed": args.seed, "laion_face_records_found": matching,
        "candidate_count": len(candidates), "caption_source": "original LAION TEXT",
    })
    with candidate_log.open("w", encoding="utf-8") as log:
        for record in candidates:
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
    atomic_json(output / "candidates.json", candidates)
    print(f"metadata shards processed: {LAION_DEPLOY_SHARDS}\nLAION-Face records found: {matching:,}\n"
          f"saved candidates: {len(candidates):,}\nmetadata candidate log: {candidate_log}", flush=True)


def download_official_deploy_shard(path, shard):
    import requests
    if path.exists():
        return
    url = f"{LAION_DEPLOY_BASE}/{LAION_DEPLOY_TEMPLATE.format(part=shard)}"
    temporary = path.with_suffix(".tmp")
    with requests.get(url, stream=True, timeout=(30, 300)) as response:
        response.raise_for_status()
        with temporary.open("wb") as file:
            for chunk in response.iter_content(1024 * 1024):
                if chunk:
                    file.write(chunk)
    temporary.replace(path)


def official_metadata_part(metadata_dir, part):
    """Return one original metadata part, downloading metadata only if needed."""
    import requests
    metadata_dir = Path(metadata_dir)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    name = LAION_META_TEMPLATE.format(part=part)
    path = metadata_dir / name
    if not path.exists():
        url = f"{LAION_META_BASE}/{name}"
        temporary = path.with_suffix(path.suffix + ".tmp")
        try:
            try:
                response_context = requests.get(url, stream=True, timeout=(30, 120))
            except requests.exceptions.SSLError:
                # the-eye.eu currently serves an expired certificate in some
                # environments; keep the official URL and make this fallback
                # explicit rather than silently switching to a mirror.
                warnings.warn("TLS verification failed for official the-eye.eu; retrying its URL without verification")
                response_context = requests.get(url, stream=True, timeout=(30, 120), verify=False)
            with response_context as response:
                response.raise_for_status()
                with temporary.open("wb") as file:
                    for chunk in response.iter_content(1024 * 1024):
                        if chunk:
                            file.write(chunk)
            temporary.replace(path)
        except Exception:
            if temporary.exists():
                temporary.unlink()
            raise RuntimeError(f"Could not download official LAION metadata part {part}: {url}")
    return path


def fetch_image(row, timeout, max_bytes, min_side):
    import requests
    from PIL import Image, ImageOps

    dimensions = {"width": None, "height": None}
    try:
        started = time.monotonic()
        with requests.get(row["url"], stream=True, timeout=(timeout, timeout),
                          headers={"User-Agent": "LAION-Face-research-subset/1.0"}) as response:
            response.raise_for_status()
            data = bytearray()
            for chunk in response.iter_content(65536):
                data.extend(chunk)
                if len(data) > max_bytes:
                    raise ValueError("image exceeds download byte limit")
                if time.monotonic() - started > timeout * 3:
                    raise ValueError("image exceeds total transfer time limit")
        raw_sha = hashlib.sha256(data).hexdigest()
        # Warning filters are process-global on Python 3.12: do not change them
        # inside concurrent workers. Enforce Pillow's limit explicitly before decoding.
        with Image.open(io.BytesIO(data)) as checked:
            dimensions = {"width": checked.width, "height": checked.height}
            if Image.MAX_IMAGE_PIXELS is not None and checked.width * checked.height > Image.MAX_IMAGE_PIXELS:
                raise ValueError(f"image {checked.width}x{checked.height} exceeds decoder pixel limit={Image.MAX_IMAGE_PIXELS}")
            checked.verify()
        with Image.open(io.BytesIO(data)) as original:
            dimensions = {"width": original.width, "height": original.height}
            if getattr(original, "is_animated", False):
                raise ValueError("animated image")
            original.load()
            rgb = ImageOps.exif_transpose(original).convert("RGB")
            width, height = rgb.size
            dimensions = {"width": width, "height": height}
            if min(width, height) < min_side:
                raise ValueError(f"image {width}x{height} smaller than min-side={min_side}")
            pixel_sha = hashlib.sha256(
                f"{width}x{height}:RGB:".encode() + rgb.tobytes()).hexdigest()
            buffer = io.BytesIO()
            rgb.save(buffer, format="PNG")
        png = buffer.getvalue()
        return {"width": width, "height": height, "source_sha256": raw_sha,
                "pixel_sha256": pixel_sha, "sha256": hashlib.sha256(png).hexdigest()}, png, None
    except (requests.RequestException, OSError, ValueError, SyntaxError, EOFError, OverflowError, MemoryError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as error:
        return dimensions, None, f"{type(error).__name__}: {error}"


def ensure_cuda_library_path():
    """Restart the CLI once with this environment's NVIDIA libraries on the loader path."""
    directories = []
    for entry in sys.path:
        base = Path(entry)
        directories.extend(sorted((base / "nvidia").glob("*/lib")))
        directories.append(base / "torch/lib")
    existing = [entry for entry in os.environ.get("LD_LIBRARY_PATH", "").split(":") if entry]
    missing = []
    for directory in directories:
        path = str(directory.resolve())
        if directory.is_dir() and path not in existing and path not in missing:
            missing.append(path)
    if missing:
        # LD_LIBRARY_PATH must be set before process startup for Linux dlopen.
        environment = {**os.environ, "LD_LIBRARY_PATH": ":".join(missing + existing)}
        os.execve(sys.executable, [sys.executable, *sys.argv], environment)


def load_face_detector(args):
    """Load only SCRFD detection, with explicit local weights and CPU/CUDA."""
    model_path = getattr(args, "face_model", None)
    if model_path is None:
        return None, None
    if not model_path.is_file():
        raise ValueError(f"SCRFD ONNX model does not exist: {model_path}")
    try:
        from importlib.metadata import version
        import onnxruntime as ort
        from insightface.model_zoo.scrfd import SCRFD
    except ImportError as error:
        raise RuntimeError("Install LAION-Face dependencies: python -m pip install -r experiments/laion_face/requirements.txt") from error
    device = getattr(args, "face_device", "cpu")
    provider = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
    providers = [provider]
    if device == "cuda":
        if provider not in ort.get_available_providers():
            raise RuntimeError("ONNX Runtime has no CUDA provider. Install experiments/laion_face/requirements.txt in this Python environment.")
        # Reuse CUDA/cuDNN libraries bundled with the project's PyTorch.
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA GPU is available. Run inside a GPU allocation and use a CUDA-enabled PyTorch environment.")
        providers = [(provider, {"device_id": 0}), "CPUExecutionProvider"]
    session_options = ort.SessionOptions()
    # Slurm restricts CPU affinity; explicit thread counts disable ORT's automatic pinning.
    session_options.intra_op_num_threads = 1
    session_options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_path), sess_options=session_options, providers=providers)
    if device == "cuda":
        if provider not in session.get_providers():
            raise RuntimeError("SCRFD CUDA provider failed to initialize; refusing CPU fallback. Check CUDA/cuDNN compatibility.")
        session.disable_fallback()
    detector = SCRFD(model_file=str(model_path), session=session)
    size = args.face_input_size
    detector.prepare(ctx_id=0 if device == "cuda" else -1,
                     input_size=(size, size), det_thresh=args.face_threshold)
    if device == "cuda":
        import numpy as np
        # Exercise actual kernels before --clean can remove any previous data.
        width, height = detector.input_size
        detector.detect(np.zeros((height, width, 3), dtype=np.uint8), max_num=0)
    print(f"SCRFD inference provider: {provider}", flush=True)
    config = {"detector": "SCRFD", "model_sha256": sha256_file(model_path),
              "insightface_version": version("insightface"), "onnxruntime_version": ort.__version__,
              "threshold": args.face_threshold, "input_size": list(detector.input_size),
              "nms_threshold": detector.nms_thresh, "provider": provider,
              "acceptance": "at least one detected face; no face-size threshold",
              "bbox_coordinates": "xyxy pixels in saved EXIF-oriented image, clipped to bounds"}
    return detector, config


class ImageProcessingError(ValueError):
    """An individual image cannot be decoded or prepared for face detection."""


def detect_faces(detector, png):
    import cv2
    import numpy as np
    from PIL import Image

    try:
        with Image.open(io.BytesIO(png)) as image:
            width, height = image.size
            bgr = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
        boxes, landmarks = detector.detect(bgr, max_num=0)
    except (OSError, ValueError, OverflowError, MemoryError, Image.DecompressionBombError,
            Image.DecompressionBombWarning, cv2.error) as error:
        raise ImageProcessingError(f"{type(error).__name__}: {error}") from error
    faces = []
    for index, box in enumerate(boxes):
        x1, y1, x2, y2, confidence = map(float, box[:5])
        if not all(np.isfinite(value) for value in (x1, y1, x2, y2, confidence)):
            raise ValueError("SCRFD returned non-finite coordinates or confidence")
        x1, x2 = max(0.0, min(width, x1)), max(0.0, min(width, x2))
        y1, y2 = max(0.0, min(height, y1)), max(0.0, min(height, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        face = {"bbox_xyxy": [x1, y1, x2, y2], "confidence": confidence,
                "bbox_normalized": [x1 / width, y1 / height, x2 / width, y2 / height],
                "area_ratio": (x2 - x1) * (y2 - y1) / (width * height)}
        if landmarks is not None:
            face["landmarks"] = np.asarray(landmarks[index]).tolist()
        faces.append(face)
    return {"faces": faces, "face_count": len(faces),
            "max_face_area_ratio": max((face["area_ratio"] for face in faces), default=0.0)}


def export_download(output, connection, count):
    records = [{**json.loads(row[0]), "status": "ok"} for row in connection.execute(
        "SELECT record FROM attempts WHERE status='ok' ORDER BY position")]
    keys = ["base_prompt_id", "sample_id", "url", "caption", "image_path", "width", "height",
            "sha256", "source_sha256", "pixel_sha256", "nsfw", "license", "status",
            "face_count", "max_face_area_ratio", "faces"]
    temporary = output / "metadata.csv.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows({**record, "faces": json.dumps(record["faces"], ensure_ascii=False)
                          if "faces" in record else ""} for record in records)
    temporary.replace(output / "metadata.csv")
    temporary = output / "metadata.jsonl.tmp"
    with temporary.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(output / "metadata.jsonl")
    with (output / "failures.jsonl").open("w", encoding="utf-8") as file:
        for position, record in connection.execute(
                "SELECT position,record FROM attempts WHERE status!='ok' ORDER BY position"):
            file.write(json.dumps({"position": position, "status": "failed", "image_path": None,
                                   "width": None, "height": None, **json.loads(record)},
                                  ensure_ascii=False) + "\n")
    attempted = connection.execute("SELECT COUNT(*) FROM attempts").fetchone()[0]
    failed = connection.execute("SELECT COUNT(*) FROM attempts WHERE status!='ok'").fetchone()[0]
    atomic_json(output / "download_status.json", {
        "complete": len(records) == count, "requested": count,
        "downloaded": len(records), "attempted": attempted, "failed": failed,
    })
    return records


def download(args, face_setup=None):
    detector, face_config = load_face_detector(args) if face_setup is None else face_setup
    output = args.output_dir
    candidates_path = output / "candidates.json"
    candidates = json.loads(candidates_path.read_text())
    config = {"count": args.count, "min_side": args.min_side,
              "max_bytes": args.max_mb * 1024 * 1024,
              "timeout": args.timeout,
              "candidates_sha256": sha256_file(candidates_path),
              "image_processing": "EXIF orientation, RGB, lossless PNG; no resize or crop",
              "duplicates": "same SAMPLE_ID, URL or decoded RGB pixel hash",
              "failed_urls": "recorded once; skipped on resume"}
    if face_config is not None:
        config["face_detection"] = face_config
    config_path = output / "selection_config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text())
        # The count is intentionally mutable so the documented 10-image smoke
        # test can resume in the same directory at 5,000 images.
        if {k: v for k, v in previous.items() if k != "count"} != {k: v for k, v in config.items() if k != "count"}:
            raise ValueError("Selection settings changed. Restore them, use --clean, or use a new directory.")
    atomic_json(config_path, config)
    (output / "images").mkdir(exist_ok=True)
    with sqlite3.connect(output / "download.sqlite3") as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS attempts (position INTEGER PRIMARY KEY, status TEXT, record TEXT)")
        existing = export_download(output, connection, args.count)
        for row in existing:
            if sha256_file(output / row["image_path"]) != row["sha256"]:
                raise ValueError(f"Saved image changed: {row['image_path']}")
        seen_ids = {r["sample_id"] for r in existing}
        seen_urls = {r["url"] for r in existing}
        seen_pixels = {r["pixel_sha256"] for r in existing}
        done = {r[0] for r in connection.execute("SELECT position FROM attempts")}
        pending = [(i, r) for i, r in enumerate(candidates) if i not in done]
        successes, attempts = len(existing), 0
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                cursor = 0
                while successes < args.count and cursor < len(pending):
                    if args.max_attempts is not None and attempts >= args.max_attempts:
                        break
                    batch_size = min(args.workers, args.count - successes)
                    if args.max_attempts is not None:
                        batch_size = min(batch_size, args.max_attempts - attempts)
                    batch = pending[cursor:cursor + batch_size]
                    cursor += len(batch)
                    results = pool.map(lambda item: fetch_image(
                        item[1], args.timeout, config["max_bytes"], args.min_side), batch)
                    # Consume in candidate order, never completion order.
                    for (position, row), (info, png, error) in zip(batch, results):
                        attempts += 1
                        if error is None and (row["sample_id"] in seen_ids or row["url"] in seen_urls
                                              or info["pixel_sha256"] in seen_pixels):
                            error = "duplicate ID, URL or decoded image"
                        if error is None and detector is not None:
                            # Run inference in the main thread, in candidate order.
                            # Runtime failures abort without marking the candidate rejected.
                            try:
                                info.update(detect_faces(detector, png))
                                if info["face_count"] == 0:
                                    error = "no_face_detected"
                            except ImageProcessingError as image_error:
                                error = f"face_processing_error: {image_error}"
                        if error:
                            status = "failed"
                            record = {**row, "image_path": None, "width": None, "height": None,
                                      **(info or {}), "status": status, "error": error}
                        else:
                            relative = f"images/{row['sample_id']}.png"
                            temporary = output / (relative + ".tmp")
                            temporary.write_bytes(png)
                            temporary.replace(output / relative)
                            status = "ok"
                            record = {**row, **info, "image_path": relative,
                                      "base_prompt_id": successes, "status": status}
                            seen_ids.add(row["sample_id"])
                            seen_urls.add(row["url"])
                            seen_pixels.add(info["pixel_sha256"])
                            successes += 1
                        connection.execute("INSERT INTO attempts VALUES (?,?,?)",
                                           (position, status, json.dumps(record, ensure_ascii=False)))
                        connection.commit()
                    print(f"Images {successes}/{args.count}; attempted this run {attempts}", flush=True)
        finally:
            export_download(output, connection, args.count)
        if successes < args.count:
            raise SystemExit(f"Incomplete: {successes}/{args.count}. Resume with the same command; "
                             "if candidates are exhausted, prepare a larger pool in a new directory.")
        total_attempted = connection.execute("SELECT COUNT(*) FROM attempts").fetchone()[0]
        failed = connection.execute("SELECT COUNT(*) FROM attempts WHERE status!='ok'").fetchone()[0]
        print(f"candidate records tried: {total_attempted}\nsuccessful downloads: {successes}\n"
              f"failed/dead URLs: {failed}\nfinal dataset path: {output.resolve()}", flush=True)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prompts(args):
    output = args.output_dir
    status = json.loads((output / "download_status.json").read_text())
    if not status["complete"]:
        raise ValueError("Finish the reference download before exporting prompts.")
    with (output / "metadata.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != status["requested"]:
        raise ValueError("Reference count does not match download status.")
    for row in rows:
        if sha256_file(output / row["image_path"]) != row["sha256"]:
            raise ValueError(f"Saved image changed: {row['image_path']}")
    builder = load_module("laion_prompt_builder", ROOT / "generation/SD3.5_prompt_v2/prepare_prompts.py")
    base = [{"prompt_id": int(r["base_prompt_id"]), "base_prompt": r["caption"],
             "sample_id": r["sample_id"], "reference_image_path": r["image_path"]} for r in rows]
    components_config = json.loads(args.components.read_text())
    components = builder.validate_components(components_config)
    expanded = builder.build_prompts(builder.validate_base_prompts(base), components)
    # All samples belong to the evaluation set; generators require a split file.
    splits = {str(p["prompt_id"]): "test" for p in expanded}
    destination = output / "prompts"
    destination.mkdir(exist_ok=True)
    expected = {"base_prompts.json": base, "prompts_v2.json": expanded,
                "prompt_splits_v2.json": splits, "components.json": components_config}
    for name, content in expected.items():
        path = destination / name
        if path.exists() and json.loads(path.read_text()) != content:
            raise ValueError(f"Refusing to replace different prompts: {path}")
    for name, content in expected.items():
        atomic_json(destination / name, content)
    print(f"Exported {len(base)} captions / {len(expanded)} prompts to {destination}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("metadata", "download", "prompts"):
        command = sub.add_parser(name)
        command.add_argument("--output-dir", type=Path, default=ROOT / "data/laion_face")
        if name in ("metadata", "download"):
            command.add_argument("--clean", action="store_true",
                                 help="Remove recognized generated outputs before running; download keeps candidates/source, metadata resets those too")
        if name == "metadata":
            command.add_argument("--cache-dir", type=Path, default=ROOT / ".cache/laion_face")
            command.add_argument("--parquet", type=Path, help="Local original shard with SAMPLE_ID/URL/TEXT")
            command.add_argument("--metadata-dir", type=Path, default=ROOT / ".cache/laion_face/laion400m-meta",
                                 help="Directory for the 32 original LAION-400M metadata Parquet parts")
            command.add_argument("--face-ids", type=Path, help="Local official laion_face_ids.pth")
            command.add_argument("--shard", type=int, choices=range(32), default=0)
            command.add_argument("--candidates", type=int, default=50000)
            command.add_argument("--seed", type=int, default=42)
        elif name == "download":
            command.add_argument("--count", type=int, default=5000)
            command.add_argument("--workers", type=int, default=8)
            command.add_argument("--timeout", type=float, default=10)
            command.add_argument("--max-mb", type=int, default=20)
            command.add_argument("--min-side", type=int, default=512,
                                 help="Minimum width AND height, at least 512 (default: 512)")
            command.add_argument("--max-attempts", type=int, help="Bound attempts this run; resume later")
            command.add_argument("--face-model", type=Path,
                                 help="Local SCRFD ONNX model; enable detection and require at least one face")
            command.add_argument("--face-device", choices=("cpu", "cuda"), default="cpu",
                                 help="SCRFD inference device; cuda requires an allocated GPU and onnxruntime-gpu (default: cpu)")
            command.add_argument("--face-threshold", type=float, default=0.5,
                                 help="SCRFD confidence threshold (default: 0.5)")
            command.add_argument("--face-input-size", type=int, default=640,
                                 help="SCRFD inference input side, a multiple of 32 (default: 640)")
        else:
            command.add_argument("--components", type=Path, default=ROOT / "data/prompts/prompt_components_v2.json")
    args = parser.parse_args()
    for key in ("count", "workers", "timeout", "max_mb", "min_side", "candidates", "max_attempts"):
        value = getattr(args, key, None)
        if value is not None and value <= 0:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.command == "download" and args.min_side < 512:
        parser.error("--min-side must be at least 512 (both width and height)")
    if args.command == "download":
        if not 0 < args.face_threshold <= 1:
            parser.error("--face-threshold must be in (0, 1]")
        if args.face_input_size <= 0 or args.face_input_size % 32:
            parser.error("--face-input-size must be a positive multiple of 32")
    return args


def main():
    args = parse_args()
    if args.command == "download" and args.face_model is not None and args.face_device == "cuda":
        ensure_cuda_library_path()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            # Validate weights/dependencies before an explicit --clean can delete data.
            face_setup = load_face_detector(args) if args.command == "download" else None
            if getattr(args, "clean", False):
                clean_output(args.output_dir, keep_candidates=args.command == "download")
            if args.command == "download":
                download(args, face_setup=face_setup)
            else:
                globals()[args.command](args)
        except Exception as error:
            atomic_json(args.output_dir / "run_error.json", {
                "command": args.command, "error_type": type(error).__name__,
                "error": str(error), "traceback": traceback.format_exc(),
            })
            raise


if __name__ == "__main__":
    main()
