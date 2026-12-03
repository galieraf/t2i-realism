"""Pinned torchvision VGG-16 FC2-ReLU features; no CLIP or L2 normalization.

This is a PyTorch implementation of the paper's VGG-16 metric variant. The
torchvision checkpoint/preprocessing differ from the authors' TensorFlow pickle;
numeric agreement with that historical extractor is not asserted.
"""
from __future__ import annotations

import fcntl
import importlib.metadata
from pathlib import Path

import numpy as np

from laion_face_experiment import atomic_json, digest_bytes, json_bytes, sha256_file

CHECKPOINT = "vgg16-397923af.pth"
CHECKPOINT_URL = f"https://download.pytorch.org/models/{CHECKPOINT}"
CHECKPOINT_HASH_PREFIX = "397923af"
FEATURE_LAYER = "classifier.4: ReLU after second Linear (fc2); classifier[:5]"
PREPROCESSING = {
    "color": "RGB", "resize_shorter_side": 256, "interpolation": "bilinear", "antialias": True,
    "center_crop": [224, 224], "input_scale": "uint8 / 255",
    "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
    "exif_orientation": "stored pixels; no automatic transpose", "face_crop": False,
}


def package_versions():
    return {name: importlib.metadata.version(name)
            for name in ("torch", "torchvision", "numpy", "Pillow", "scipy")}


def fc2_relu_features(model, inputs):
    """Stop at classifier[4], not raw Linear[3] or final class logits[6]."""
    import torch

    hidden = torch.flatten(model.avgpool(model.features(inputs)), 1)
    return model.classifier[:5](hidden)


class VGG16Encoder:
    def __init__(self, weights_dir, device="cpu", offline=False):
        self.weights_dir, self.device, self.offline = Path(weights_dir), device, offline
        self.model = None
        self._protocol = None

    def protocol(self):
        if self._protocol is not None:
            return self._protocol
        import torch

        path = self.weights_dir / CHECKPOINT
        if not path.is_file():
            if self.offline:
                raise FileNotFoundError(f"Missing offline VGG-16 checkpoint: {path}")
            self.weights_dir.mkdir(parents=True, exist_ok=True)
            with (self.weights_dir / ".download.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not path.is_file():
                    temporary = path.with_suffix(".pth.tmp")
                    torch.hub.download_url_to_file(CHECKPOINT_URL, str(temporary),
                                                   hash_prefix=CHECKPOINT_HASH_PREFIX)
                    temporary.replace(path)
        digest = sha256_file(path)
        if not digest.startswith(CHECKPOINT_HASH_PREFIX):
            raise ValueError(f"Invalid VGG-16 checkpoint checksum: {path}")
        self._protocol = {
            "extractor": "torchvision.models.vgg16", "weights": "VGG16_Weights.IMAGENET1K_V1",
            "checkpoint": CHECKPOINT, "checkpoint_url": CHECKPOINT_URL, "checkpoint_sha256": digest,
            "feature_layer": FEATURE_LAYER, "feature_dimension": 4096, "preprocessing": PREPROCESSING,
            "feature_dtype": "float32", "l2_normalization": False, "eval_mode": True,
            "autocast": False, "tf32": False, "device": str(self.device), "versions": package_versions(),
            "implementation_sha256": sha256_file(Path(__file__)),
            "historical_compatibility": "same VGG-16 metric method; different weights/preprocessing from TF vgg16.pkl",
        }
        return self._protocol

    def load(self):
        if self.model is not None:
            return
        self.protocol()
        import torch
        from torchvision.models import vgg16, VGG16_Weights

        # vgg16(weights=None) avoids implicit downloads; the pinned file is loaded explicitly.
        model = vgg16(weights=None, init_weights=False)
        model.load_state_dict(torch.load(self.weights_dir / CHECKPOINT, map_location="cpu", weights_only=True))
        self.model = model.to(device=self.device, dtype=torch.float32).eval()
        self.preprocess = VGG16_Weights.IMAGENET1K_V1.transforms(antialias=True)

    def images(self, paths):
        import torch
        from PIL import Image

        self.load()
        inputs = []
        for path in paths:
            with Image.open(path) as image:
                inputs.append(self.preprocess(image.convert("RGB")))
        with torch.inference_mode():
            features = fc2_relu_features(self.model, torch.stack(inputs).to(self.device))
        return features.float().cpu().numpy()


def cached_features(items, protocol, cache_dir, batch_size, encode):
    """Cache unnormalized FP32 features in resumable batches, with row manifests.

    Returns a memory-mapped full collection. The cached collection and all batches
    are content addressed, independent of image paths. Each collection carries its
    ordered image hashes; the evaluator separately saves the full ID metadata.
    """
    if not items or batch_size < 1:
        raise ValueError("Feature extraction needs images and a positive batch size.")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    identities = [item["sha256"] for item in items]
    dimension = protocol["feature_dimension"]

    def check(features, count):
        if (features.shape != (count, dimension) or features.dtype != np.float32
                or not np.isfinite(features).all()):
            raise ValueError("Invalid VGG feature cache: expected finite float32 FC2 features.")

    key = digest_bytes(json_bytes({"image_sha256": identities, "protocol": protocol,
                                   "extraction_batch_size": batch_size}))
    target, sidecar = cache_dir / f"{key}.npy", cache_dir / f"{key}.json"
    manifest = {"image_sha256": identities, "protocol": protocol, "batch_size": batch_size}
    with (cache_dir / f"{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            import json
            if not sidecar.is_file() or json.loads(sidecar.read_text()) != manifest:
                raise ValueError(f"Feature cache manifest mismatch: {target}")
            features = np.load(target, mmap_mode="r", allow_pickle=False)
            check(features, len(items))
            return features
        temporary = target.with_suffix(".npy.tmp")
        output = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32,
                                          shape=(len(items), dimension))
        for start in range(0, len(items), batch_size):
            batch = items[start:start + batch_size]
            batch_key = digest_bytes(json_bytes({"image_sha256": identities[start:start + batch_size],
                                                 "protocol": protocol, "batch_size": batch_size}))
            batch_path = cache_dir / f"batch-{batch_key}.npy"
            with (cache_dir / f"batch-{batch_key}.lock").open("a") as batch_lock:
                fcntl.flock(batch_lock, fcntl.LOCK_EX)
                if batch_path.exists():
                    features = np.load(batch_path, mmap_mode="r", allow_pickle=False)
                else:
                    features = np.asarray(encode([Path(item["image_path"]) for item in batch]), dtype=np.float32)
                    check(features, len(batch))
                    batch_temp = batch_path.with_suffix(".npy.tmp")
                    with batch_temp.open("wb") as file:
                        np.save(file, features, allow_pickle=False)
                    batch_temp.replace(batch_path)
                check(features, len(batch))
                output[start:start + len(batch)] = features
        output.flush()
        del output
        atomic_json(sidecar, manifest)
        temporary.replace(target)
        features = np.load(target, mmap_mode="r", allow_pickle=False)
        check(features, len(items))
        return features
