"""Prepare the local survey from its tracked example source manifest.

Run with .venv/bin/python from the repository root. Images are verified and
copied byte for byte, except real-photo tasks, whose two options are normalized
identically to 512px PNG. No score filtering or model inference.
"""
from pathlib import Path
import hashlib
import io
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
        with Image.open(source) as image:
            if value.get("displaySize"):
                if image.width != image.height:
                    raise ValueError(f"Real-photo stimuli must be square: {source}")
                size = value["displaySize"]
                prepared = image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
                prepared.info.clear()
                encoded = io.BytesIO()
                prepared.save(encoded, format="PNG")
                content = encoded.getvalue()
                width, height = prepared.size
            else:
                width, height = image.size
        asset_digest = hashlib.sha256(content).hexdigest()
        suffix = ".png" if value.get("displaySize") else source.suffix.lower()
        filename = asset_digest[:24] + suffix
        target = ASSETS / filename
        if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != asset_digest:
            target.write_bytes(content)
        source_records[filename] = {"source": str(source), "source_sha256": digest,
                                   "sha256": asset_digest,
                                   "bytes": len(content), "width": width, "height": height}
        return {"id": value["id"], "src": "assets/" + filename,
                "width": width, "height": height}

    study = convert(json.loads((PROJECT / "example_sources.json").read_text()))
    assert len(study["trials"]) == 10
    assert {kind: sum(trial["criterion"] == kind for trial in study["trials"])
            for kind in ("quality", "correspondence", "attention", "real_photo")} == {
                "quality": 4, "correspondence": 3, "attention": 1, "real_photo": 2}
    for trial in study["trials"]:
        if trial["criterion"] == "real_photo":
            assert len(trial["real"]) == len(trial["generated"]) == 1
            assert all(image["width"] == image["height"] == 512
                       for image in trial["real"] + trial["generated"])
    (DIST / "data/study.json").write_text(json.dumps(study, ensure_ascii=False, indent=2) + "\n")
    (PROJECT / "asset_sources.json").write_text(json.dumps(source_records, ensure_ascii=False, indent=2) + "\n")
    print(f"Prepared {len(study['trials'])} tasks and {len(source_records)} image assets.")
    print(f"Asset size: {sum(row['bytes'] for row in source_records.values()) / 1024**2:.1f} MiB.")


if __name__ == "__main__":
    main()
