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
from pathlib import Path
import sqlite3
import time
import warnings

ROOT = Path(__file__).resolve().parents[1]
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
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as original:
                if getattr(original, "is_animated", False):
                    raise ValueError("animated image")
                original.load()
                rgb = ImageOps.exif_transpose(original).convert("RGB")
                width, height = rgb.size
                if min(width, height) < min_side:
                    raise ValueError(f"image smaller than min-side={min_side}")
                pixel_sha = hashlib.sha256(
                    f"{width}x{height}:RGB:".encode() + rgb.tobytes()).hexdigest()
                buffer = io.BytesIO()
                rgb.save(buffer, format="PNG")
        png = buffer.getvalue()
        return {"width": width, "height": height, "source_sha256": raw_sha,
                "pixel_sha256": pixel_sha, "sha256": hashlib.sha256(png).hexdigest()}, png, None
    except (requests.RequestException, OSError, ValueError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as error:
        return None, None, f"{type(error).__name__}: {error}"


def export_download(output, connection, count):
    records = [json.loads(row[0]) for row in connection.execute(
        "SELECT record FROM attempts WHERE status='ok' ORDER BY position")]
    keys = ["base_prompt_id", "sample_id", "url", "caption", "image_path", "width", "height",
            "sha256", "source_sha256", "pixel_sha256", "nsfw", "license"]
    temporary = output / "metadata.csv.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(output / "metadata.csv")
    with (output / "failures.jsonl").open("w", encoding="utf-8") as file:
        for position, record in connection.execute(
                "SELECT position,record FROM attempts WHERE status!='ok' ORDER BY position"):
            file.write(json.dumps({"position": position, **json.loads(record)}, ensure_ascii=False) + "\n")
    attempted = connection.execute("SELECT COUNT(*) FROM attempts").fetchone()[0]
    failed = connection.execute("SELECT COUNT(*) FROM attempts WHERE status!='ok'").fetchone()[0]
    atomic_json(output / "download_status.json", {
        "complete": len(records) == count, "requested": count,
        "downloaded": len(records), "attempted": attempted, "failed": failed,
    })
    return records


def download(args):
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
    config_path = output / "selection_config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text())
        # The count is intentionally mutable so the documented 10-image smoke
        # test can resume in the same directory at 5,000 images.
        if {k: v for k, v in previous.items() if k != "count"} != {k: v for k, v in config.items() if k != "count"}:
            raise ValueError("Selection settings changed. Restore them or use a new directory.")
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
                        if error:
                            status, record = "failed", {**row, "error": error}
                        else:
                            relative = f"images/{row['sample_id']}.png"
                            temporary = output / (relative + ".tmp")
                            temporary.write_bytes(png)
                            temporary.replace(output / relative)
                            status = "ok"
                            record = {**row, **info, "image_path": relative,
                                      "base_prompt_id": successes}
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
    builder = load_module("laion_prompt_builder", ROOT / "scripts/SD3.5_prompt_v2/prepare_prompts.py")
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
        command.add_argument("--output-dir", type=Path, default=ROOT / "data/laion_face_5k")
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
            command.add_argument("--min-side", type=int, default=256)
            command.add_argument("--max-attempts", type=int, help="Bound attempts this run; resume later")
        else:
            command.add_argument("--components", type=Path, default=ROOT / "data/prompts/prompt_components_v2.json")
    args = parser.parse_args()
    for key in ("count", "workers", "timeout", "max_mb", "min_side", "candidates", "max_attempts"):
        value = getattr(args, key, None)
        if value is not None and value <= 0:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    return args


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        globals()[args.command](args)


if __name__ == "__main__":
    main()
