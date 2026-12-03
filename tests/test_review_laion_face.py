"""Exercise durable decisions, exports, file boundaries and the HTTP review API."""

import csv
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("review_laion_face", ROOT / "experiments/laion_face/review_laion_face.py")
gallery_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gallery_module)


class GalleryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.dataset = self.root / "dataset"
        (self.dataset / "images").mkdir(parents=True)
        self.rows = []
        for order, sid in enumerate(("3707742013755", "3039829012196", "9007199254740993")):
            if gallery_module.Image:
                gallery_module.Image.new("RGB", (100, 80), (order * 60, 100, 170)).save(self.dataset / "images" / (sid + ".png"))
            else:
                (self.dataset / "images" / (sid + ".png")).write_bytes(b"test-image")
            self.rows.append({"base_prompt_id": str(order), "sample_id": sid,
                              "caption": '  Portrait, "naïve"\nSecond line  ',
                              "image_path": "images/{}.png".format(sid), "width": "100", "height": "80",
                              "face_count": "1", "max_face_area_ratio": "0.05", "status": "ok",
                              "faces": json.dumps([{"bbox_xyxy": [10, 10, 30, 30], "confidence": 0.9}])})
        self.write_metadata(self.rows)
        self.db = self.root / "reviews.sqlite3"
        self.cache = self.root / "cache"
        self.gallery = gallery_module.Gallery(self.dataset, self.db, self.cache)
        self.metadata_before = (self.dataset / "metadata.csv").read_bytes()

    def tearDown(self):
        self.temp.cleanup()

    def write_metadata(self, rows):
        with (self.dataset / "metadata.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    def update(self, sid=None, **changes):
        sid = sid or self.rows[0]["sample_id"]
        current = self.gallery.detail(sid)["review"]
        return self.gallery.update(dict(sample_id=sid, expected_revision=current["revision"], **changes))

    def test_review_survives_restart_without_changing_source_and_preserves_caption(self):
        sid = self.rows[0]["sample_id"]
        review = self.update(decision="keep", note="Good portrait", tags=["portrét", "portrét", "  tvář "])
        self.assertEqual(review["tags"], ["portrét", "tvář"])
        reopened = gallery_module.Gallery(self.dataset, self.db, self.cache)
        self.assertEqual(reopened.detail(sid)["review"], review)
        self.assertEqual(reopened.catalog()["items"][0]["caption"], self.rows[0]["caption"])
        self.assertEqual((self.dataset / "metadata.csv").read_bytes(), self.metadata_before)
        self.update(decision="unreviewed")
        self.assertEqual(self.gallery.detail(sid)["review"]["note"], "Good portrait")

    def test_stale_revision_is_rejected_and_does_not_overwrite_newer_decision(self):
        self.update(decision="keep")
        with self.assertRaises(gallery_module.ConflictError):
            self.gallery.update({"sample_id": self.rows[0]["sample_id"], "expected_revision": 0, "decision": "exclude"})
        self.assertEqual(self.gallery.detail(self.rows[0]["sample_id"])["review"]["decision"], "keep")

    def test_exports_only_requested_decisions_with_original_ids_and_nested_faces(self):
        self.update(decision="keep", note="nice, clear", tags=["portrét"])
        self.update(self.rows[1]["sample_id"], decision="exclude")
        self.update(self.rows[2]["sample_id"], decision="keep")
        json_rows = [json.loads(line) for line in self.gallery.export("keep", "jsonl").decode().splitlines()]
        self.assertEqual([row["sample_id"] for row in json_rows], [self.rows[0]["sample_id"], self.rows[2]["sample_id"]])
        self.assertEqual([row["base_prompt_id"] for row in json_rows], ["0", "2"])
        self.assertIsInstance(json_rows[0]["faces"], list)
        self.assertEqual(json_rows[0]["review_tags"], ["portrét"])
        csv_rows = list(csv.DictReader(io.StringIO(self.gallery.export("keep", "csv").decode("utf-8-sig"))))
        self.assertEqual(csv_rows[0]["caption"], self.rows[0]["caption"])
        self.assertEqual(json.loads(csv_rows[0]["faces"])[0]["bbox_xyxy"], [10, 10, 30, 30])
        self.assertEqual(len(list(csv.DictReader(io.StringIO(self.gallery.export("later", "csv").decode("utf-8-sig"))))), 0)
        self.assertEqual(len(self.gallery.export("all", "jsonl").decode().splitlines()), 3)

    def test_bad_updates_are_rejected_without_writing(self):
        for changes in ({"decision": "delete"}, {"note": 3}, {"tags": "not a list"}, {"tags": ["x" * 81]}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.update(**changes)
        self.assertEqual(self.gallery.reviews(), {})

    def test_image_paths_cannot_escape_dataset_even_through_symlink(self):
        outside = self.root / "private.png"
        outside.write_bytes(b"private")
        for relative in ("../private.png", "images/escape.png"):
            if "escape" in relative:
                (self.dataset / relative).symlink_to(outside)
            rows = [dict(self.rows[0], image_path=relative)]
            self.write_metadata(rows)
            with self.subTest(relative=relative), self.assertRaisesRegex(ValueError, "escapes dataset"):
                gallery_module.Gallery(self.dataset, self.db, self.cache)

    def test_symlinked_dataset_uses_same_reviews_and_thumbnails_leave_images_intact(self):
        linked = self.root / "linked-dataset"
        linked.symlink_to(self.dataset, target_is_directory=True)
        self.update(decision="later")
        reopened = gallery_module.Gallery(linked, self.db, self.cache)
        self.assertEqual(reopened.detail(self.rows[0]["sample_id"])["review"]["decision"], "later")
        record = self.gallery.records[0]
        before = record["path"].read_bytes()
        thumbnail = self.gallery.thumbnail(record)
        self.assertTrue(thumbnail.is_file())
        self.assertEqual(record["path"].read_bytes(), before)
        self.assertEqual(self.gallery.thumbnail(record), thumbnail)

    def test_jsonl_fallback_and_missing_images_are_visible(self):
        (self.dataset / "metadata.csv").unlink()
        native_rows = [dict(row, faces=json.loads(row["faces"])) for row in self.rows]
        (self.dataset / "metadata.jsonl").write_text("\n".join(json.dumps(row) for row in native_rows), encoding="utf-8")
        (self.dataset / self.rows[1]["image_path"]).unlink()
        reopened = gallery_module.Gallery(self.dataset, self.db, self.cache)
        self.assertEqual(len(reopened.records), 3)
        self.assertFalse(reopened.catalog()["items"][1]["image_available"])

    def test_http_gallery_media_export_and_write_token(self):
        server = gallery_module.GalleryServer(("127.0.0.1", 0), self.gallery)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = "http://127.0.0.1:{}".format(server.server_port)
        try:
            with urlopen(base + "/") as response:
                self.assertEqual(response.status, 200)
                page = response.read()
                self.assertIn(b'<html lang="en">', page)
                self.assertIn(b"Photo review", page)
            with urlopen(base + "/api/catalog") as response:
                catalog = json.load(response)
            self.assertEqual(len(catalog["items"]), 3)
            self.assertNotIn("path", catalog["items"][0])
            sid = self.rows[0]["sample_id"]
            payload = json.dumps({"sample_id": sid, "expected_revision": 0, "decision": "keep"}).encode()
            request = Request(base + "/api/review", data=payload, headers={"Content-Type": "application/json"})
            with self.assertRaises(HTTPError) as error:
                urlopen(request)
            self.assertEqual(error.exception.code, 403)
            request.add_header("X-Gallery-Token", catalog["token"])
            with urlopen(request) as response:
                self.assertEqual(json.load(response)["review"]["decision"], "keep")
            with self.assertRaises(HTTPError) as stale:
                urlopen(request)
            self.assertEqual(stale.exception.code, 409)
            with urlopen(base + "/media/" + sid) as response:
                image = response.read()
                self.assertEqual(image, (self.dataset / self.rows[0]["image_path"]).read_bytes())
                self.assertIn("ETag", response.headers)
            with urlopen(base + "/media/" + sid + "?size=thumb") as response:
                self.assertGreater(len(response.read()), 0)
            with urlopen(base + "/api/export?decision=keep&format=csv") as response:
                self.assertIn("attachment", response.headers["Content-Disposition"])
                self.assertIn(sid.encode(), response.read())
            for path in ("/media/../../private.png", "/../review_laion_face.py", "/api/items/unknown"):
                with self.subTest(path=path), self.assertRaises(HTTPError) as error:
                    urlopen(base + path)
                self.assertEqual(error.exception.code, 404)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    unittest.main()
