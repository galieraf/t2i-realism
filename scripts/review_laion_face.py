#!/usr/bin/env python3
"""Local LAION-Face review gallery; source images and metadata stay untouched."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import secrets
import socket
import sqlite3
import sys
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
from urllib.parse import parse_qs, unquote, urlsplit

try:
    from PIL import Image, ImageOps
except ImportError:
    Image = ImageOps = None

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).resolve().with_name("laion_face_gallery")
DECISIONS = ("unreviewed", "keep", "exclude", "later")
EMPTY_REVIEW = {"decision": "unreviewed", "note": "", "tags": [], "revision": 0, "updated_at": None}


class ConflictError(ValueError):
    def __init__(self, review):
        super().__init__("Фото уже изменено в другой вкладке. Проверьте актуальное решение и повторите сохранение.")
        self.review = review


def number(value, default=0):
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else default
    except (TypeError, ValueError):
        return default


class Gallery:
    def __init__(self, dataset, review_db, cache_dir, goal=1000):
        self.dataset = Path(dataset).resolve(strict=True)
        self.review_db = Path(review_db).resolve()
        self.cache_dir = Path(cache_dir).resolve()
        self.goal = goal
        self.token = secrets.token_urlsafe(32)
        self.lock = threading.RLock()
        self.thumbnail_slots = threading.BoundedSemaphore(4)
        self.records = self.load_records()
        self.by_id = {record["sample_id"]: record for record in self.records}
        self.review_db.parent.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS reviews (
                dataset TEXT NOT NULL, sample_id TEXT NOT NULL,
                decision TEXT NOT NULL, note TEXT NOT NULL, tags TEXT NOT NULL,
                revision INTEGER NOT NULL, updated_at TEXT NOT NULL,
                PRIMARY KEY (dataset, sample_id))""")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(str(self.review_db), timeout=15)
        try:
            with db:
                yield db
        finally:
            db.close()

    def load_records(self):
        csv.field_size_limit(16 * 1024 * 1024)
        metadata = self.dataset / "metadata.csv"
        if metadata.is_file():
            with metadata.open(encoding="utf-8-sig", newline="") as file:
                rows = list(csv.DictReader(file))
        else:
            metadata = self.dataset / "metadata.jsonl"
            with metadata.open(encoding="utf-8") as file:
                rows = [json.loads(line) for line in file if line.strip()]
        if not rows:
            raise ValueError("No downloaded records in {}".format(metadata))
        records, seen = [], set()
        for order, original in enumerate(rows):
            sid = str(original.get("sample_id", ""))
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", sid) or sid in seen:
                raise ValueError("Invalid or duplicate sample_id: {!r}".format(sid))
            seen.add(sid)
            relative = original.get("image_path") or "images/{}.png".format(sid)
            image_path = (self.dataset / relative).resolve()
            try:
                image_path.relative_to(self.dataset)
            except ValueError:
                raise ValueError("Image path escapes dataset: {}".format(relative))
            faces = original.get("faces") or []
            if isinstance(faces, str):
                faces = json.loads(faces)
            if not isinstance(faces, list):
                raise ValueError("Invalid faces for {}".format(sid))
            records.append({
                "sample_id": sid, "order": order,
                "caption": str(original.get("caption") or ""),
                "width": int(number(original.get("width"))),
                "height": int(number(original.get("height"))),
                "face_count": int(number(original.get("face_count"), len(faces))),
                "max_face_area_ratio": number(original.get("max_face_area_ratio")),
                "image_available": image_path.is_file(),
                "faces": faces, "original": original, "path": image_path,
            })
        return records

    def reviews(self):
        with self.connect() as db:
            rows = db.execute("SELECT sample_id, decision, note, tags, revision, updated_at FROM reviews WHERE dataset = ?",
                              (str(self.dataset),)).fetchall()
        return {row[0]: {"decision": row[1], "note": row[2], "tags": json.loads(row[3]),
                         "revision": row[4], "updated_at": row[5]} for row in rows}

    def catalog(self):
        with self.lock:
            reviews = self.reviews()
            items = [{key: value for key, value in record.items() if key not in ("faces", "original", "path")}
                     for record in self.records]
            for item in items:
                item["review"] = reviews.get(item["sample_id"], dict(EMPTY_REVIEW))
                item["boxes"] = [face["bbox_xyxy"] for face in self.by_id[item["sample_id"]]["faces"] if "bbox_xyxy" in face]
        return {"items": items, "goal": self.goal, "token": self.token,
                "thumbnails": Image is not None, "dataset_name": self.dataset.name}

    def detail(self, sid):
        record = self.by_id[sid]
        with self.lock:
            review = self.reviews().get(sid, dict(EMPTY_REVIEW))
        return {"sample_id": sid, "faces": record["faces"], "original": record["original"], "review": review}

    def update(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("Expected a JSON object")
        sid = payload.get("sample_id")
        if not isinstance(sid, str) or sid not in self.by_id:
            raise ValueError("Unknown sample_id")
        revision = payload.get("expected_revision")
        if not isinstance(revision, int) or isinstance(revision, bool) or revision < 0:
            raise ValueError("expected_revision must be a nonnegative integer")
        changes = {key: payload[key] for key in ("decision", "note", "tags") if key in payload}
        if not changes:
            raise ValueError("No review changes")
        if "decision" in changes and changes["decision"] not in DECISIONS:
            raise ValueError("Unknown decision")
        if "note" in changes and (not isinstance(changes["note"], str) or len(changes["note"]) > 10000):
            raise ValueError("Note must be text up to 10000 characters")
        if "tags" in changes:
            tags = changes["tags"]
            if not isinstance(tags, list) or len(tags) > 30 or any(not isinstance(tag, str) or len(tag) > 80 for tag in tags):
                raise ValueError("Tags must be a list of up to 30 short strings")
            changes["tags"] = list(dict.fromkeys(tag.strip() for tag in tags if tag.strip()))
        with self.lock, self.connect() as db:
            # Serialize across processes as well as threads; a stale tab cannot overwrite a newer review.
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT decision, note, tags, revision, updated_at FROM reviews WHERE dataset = ? AND sample_id = ?",
                             (str(self.dataset), sid)).fetchone()
            current = dict(EMPTY_REVIEW) if row is None else {
                "decision": row[0], "note": row[1], "tags": json.loads(row[2]), "revision": row[3], "updated_at": row[4]}
            if current["revision"] != revision:
                raise ConflictError(current)
            review = dict(current, **changes)
            review["revision"] += 1
            review["updated_at"] = datetime.now(timezone.utc).isoformat()
            db.execute("INSERT OR REPLACE INTO reviews VALUES (?, ?, ?, ?, ?, ?, ?)",
                       (str(self.dataset), sid, review["decision"], review["note"],
                        json.dumps(review["tags"], ensure_ascii=False), review["revision"], review["updated_at"]))
        return review

    def export(self, decision, file_format):
        if decision not in DECISIONS + ("all",):
            raise ValueError("Unknown export decision")
        if file_format not in ("csv", "jsonl"):
            raise ValueError("Unknown export format")
        with self.lock:
            reviews = self.reviews()
        rows = []
        for record in self.records:
            review = reviews.get(record["sample_id"], dict(EMPTY_REVIEW))
            if decision != "all" and review["decision"] != decision:
                continue
            row = dict(record["original"])
            # Keep source base_prompt_id unchanged; sample_id remains a string for lossless round trips.
            row.update(sample_id=record["sample_id"], faces=record["faces"])
            row.update({"review_" + key: value for key, value in review.items()})
            rows.append(row)
        if file_format == "jsonl":
            return "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows).encode("utf-8")
        fields = list(dict.fromkeys(key for record in self.records for key in record["original"]))
        fields = list(dict.fromkeys(fields + ["faces"] + ["review_" + key for key in EMPTY_REVIEW]))
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})
        return buffer.getvalue().encode("utf-8-sig")

    def thumbnail(self, record):
        if Image is None:
            return record["path"]
        stat = record["path"].stat()
        key = hashlib.sha256((str(record["path"]) + str(stat.st_mtime_ns) + str(stat.st_size)).encode()).hexdigest()
        target = self.cache_dir / (key + ".jpg")
        if target.is_file():
            return target
        with self.thumbnail_slots:
            if target.is_file():
                return target
            temp = target.with_name(target.name + "." + secrets.token_hex(6) + ".tmp")
            try:
                with Image.open(record["path"]) as image:
                    image = ImageOps.exif_transpose(image)
                    image.thumbnail((480, 480))
                    image.convert("RGB").save(temp, "JPEG", quality=82, optimize=True)
                os.replace(str(temp), str(target))
            finally:
                if temp.exists():
                    temp.unlink()
        return target


class GalleryServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, gallery):
        self.gallery = gallery
        self.allowed_hosts = {"localhost", "127.0.0.1", "::1", address[0], socket.gethostname()}
        self.any_host = address[0] == "0.0.0.0"
        super().__init__(address, GalleryHandler)


class GalleryHandler(BaseHTTPRequestHandler):
    server_version = "LAIONReview/1.0"

    def log_message(self, message, *args):
        # Hundreds of lazy-loaded thumbnails should not bury startup instructions.
        if len(args) > 1 and str(args[1]).startswith(("4", "5")):
            super().log_message(message, *args)

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        super().end_headers()

    def respond(self, data, content_type="application/json; charset=utf-8", status=200, cache="no-store", filename=None):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
        compress = len(data) > 4096 and "gzip" in self.headers.get("Accept-Encoding", "") and filename is None
        if compress:
            data = gzip.compress(data)
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        if compress:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        if filename:
            self.send_header("Content-Disposition", 'attachment; filename="{}"'.format(filename))
        self.end_headers()
        self.wfile.write(data)

    def allowed_host(self):
        hostname = urlsplit("//" + self.headers.get("Host", "")).hostname
        if self.server.any_host or hostname in self.server.allowed_hosts:
            return True
        self.respond({"error": "Unsupported Host header", "error_code": "forbidden_host"}, status=403)
        return False

    def do_GET(self):
        if not self.allowed_host():
            return
        gallery = self.server.gallery
        url = urlsplit(self.path)
        path = unquote(url.path)
        query = parse_qs(url.query)
        try:
            if path == "/api/catalog":
                self.respond(gallery.catalog())
            elif path.startswith("/api/items/"):
                self.respond(gallery.detail(path[len("/api/items/"):]))
            elif path == "/api/export":
                decision = query.get("decision", ["keep"])[0]
                file_format = query.get("format", ["csv"])[0]
                data = gallery.export(decision, file_format)
                self.respond(data, "text/csv; charset=utf-8" if file_format == "csv" else "application/x-ndjson; charset=utf-8",
                             filename="laion-face-{}.{}".format(decision, file_format))
            elif path.startswith("/media/"):
                record = gallery.by_id[path[len("/media/"):]]
                file = gallery.thumbnail(record) if query.get("size", [""])[0] == "thumb" else record["path"]
                self.send_file(file, "private, max-age=3600")
            elif path in ("/", "/index.html", "/app.js", "/i18n.js", "/style.css"):
                self.send_file(ASSETS / ("index.html" if path == "/" else path[1:]), "no-cache")
            else:
                self.respond({"error": "Not found", "error_code": "not_found"}, status=404)
        except (KeyError, FileNotFoundError):
            self.respond({"error": "Фото или файл не найден", "error_code": "media_not_found"}, status=404)
        except ValueError as error:
            self.respond({"error": str(error), "error_code": "invalid_request"}, status=400)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as error:
            print("Gallery request failed: {}".format(error), file=sys.stderr)
            self.respond({"error": "Не удалось прочитать данные. Подробности в терминале сервера.", "error_code": "read_failed"}, status=500)

    def send_file(self, file, cache):
        with file.open("rb") as stream:
            stat = os.fstat(stream.fileno())
            etag = '"{}-{}"'.format(stat.st_mtime_ns, stat.st_size)
            if self.headers.get("If-None-Match") == etag:
                self.send_response(304)
                self.send_header("ETag", etag)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(str(file))[0] or "application/octet-stream")
            self.send_header("Content-Length", str(stat.st_size))
            self.send_header("Cache-Control", cache)
            self.send_header("ETag", etag)
            self.end_headers()
            import shutil
            shutil.copyfileobj(stream, self.wfile)

    def do_POST(self):
        if not self.allowed_host():
            return
        if self.path != "/api/review":
            self.respond({"error": "Not found", "error_code": "not_found"}, status=404)
            return
        token = self.headers.get("X-Gallery-Token", "")
        origin = self.headers.get("Origin")
        if not secrets.compare_digest(token, self.server.gallery.token) or (origin and urlsplit(origin).netloc != self.headers.get("Host")):
            self.respond({"error": "Откройте галерею заново перед сохранением", "error_code": "session_expired"}, status=403)
            return
        try:
            if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
                raise ValueError("Expected application/json")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 65536:
                raise ValueError("Invalid request size")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            self.respond({"review": self.server.gallery.update(payload)})
        except ConflictError as error:
            self.respond({"error": str(error), "error_code": "review_conflict", "review": error.review}, status=409)
        except (ValueError, TypeError) as error:
            self.respond({"error": str(error), "error_code": "invalid_request"}, status=400)
        except sqlite3.Error as error:
            print("Review save failed: {}".format(error), file=sys.stderr)
            self.respond({"error": "Не удалось сохранить решение. Проверьте доступ к базе и повторите.", "error_code": "save_failed"}, status=500)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/laion_face")
    parser.add_argument("--review-db", type=Path, default=ROOT / "data/laion_face_reviews.sqlite3")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache/laion_face_gallery/thumbnails")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--goal", type=int, default=1000)
    args = parser.parse_args()
    if args.goal < 1:
        parser.error("--goal must be positive")
    try:
        gallery = Gallery(args.dataset, args.review_db, args.cache_dir, args.goal)
        server = GalleryServer((args.host, args.port), gallery)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, "Cannot start gallery: {}\n".format(error))
    print("\nLAION-Face gallery: http://{}:{}".format(args.host, server.server_port), flush=True)
    print("{} photos | target: {} | reviews: {}".format(len(gallery.records), args.goal, gallery.review_db), flush=True)
    print("Stop with Ctrl+C. Decisions survive server restarts.\n", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
