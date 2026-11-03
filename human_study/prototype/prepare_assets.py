"""Prepare the local survey from its tracked example source manifest.

Run with .venv/bin/python from the repository root. Images are verified and
copied byte for byte; no recompression, score filtering or model inference.
"""
from pathlib import Path
import hashlib
import json

from PIL import Image


PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT.parents[1]
DIST = PROJECT / "dist"
ASSETS = DIST / "assets"


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    (DIST / "data").mkdir(exist_ok=True)
    source_records = {}

    def convert(value):
        if isinstance(value, list):
            return [convert(item) for item in value]
        if not isinstance(value, dict):
            return value
        if "source" not in value:
            return {key: convert(item) for key, item in value.items()}
        source = ROOT / value["source"]
        content = source.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if digest != value["sha256"]:
            raise ValueError(f"Source hash mismatch: {source}")
        filename = digest[:24] + source.suffix.lower()
        target = ASSETS / filename
        if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            target.write_bytes(content)
        with Image.open(source) as image:
            width, height = image.size
        source_records[filename] = {"source": str(source), "sha256": digest,
                                   "bytes": len(content), "width": width, "height": height}
        return {"id": value["id"], "src": "assets/" + filename,
                "width": width, "height": height}

    study = convert(json.loads((PROJECT / "example_sources.json").read_text()))
    assert len(study["trials"]) == 10
    for trial in study["trials"]:
        if trial.get("collectionDesign") == "matched-source-v1":
            ids = [image["id"] for image in trial["reference"]]
            assert ids == [image["id"] for image in trial["baseline"]]
            assert ids == [image["id"] for image in trial["modified"]]
    (DIST / "data/study.json").write_text(json.dumps(study, ensure_ascii=False, indent=2) + "\n")
    (PROJECT / "asset_sources.json").write_text(json.dumps(source_records, ensure_ascii=False, indent=2) + "\n")
    print(f"Prepared {len(study['trials'])} tasks and {len(source_records)} unchanged source images.")
    print(f"Asset size: {sum(row['bytes'] for row in source_records.values()) / 1024**2:.1f} MiB.")


if __name__ == "__main__":
    main()
