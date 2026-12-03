"""Paired CLIP distances and resumable, content-addressed embedding storage."""
from __future__ import annotations

import fcntl
from pathlib import Path

import numpy as np

from laion_face_experiment import digest_bytes, json_bytes


def unit_features(features, count):
    features = np.asarray(features, dtype=np.float32)
    if (features.ndim != 2 or features.shape[0] != count or features.shape[1] == 0
            or not np.isfinite(features).all()):
        raise ValueError("Invalid CLIP embeddings: expected a finite (count, dimension) array.")
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError("Zero CLIP embedding.")
    return features / norms


def paired_cosine_distances(generated, real_images, captions):
    """Row i always refers to the same base_prompt_id in all three arrays."""
    if generated.shape != real_images.shape or generated.shape != captions.shape:
        raise ValueError("Paired embedding arrays must have identical shapes.")
    generated, real_images, captions = [unit_features(x, len(x))
                                       for x in (generated, real_images, captions)]
    return tuple(np.clip(1 - np.sum(generated * target, axis=1), 0, 2)
                 for target in (real_images, captions))


def cached_embeddings(items, identities, kind, protocol, cache_dir, batch_size, encode):
    """Cache normalized batches by ordered content hashes, modality, and protocol."""
    if len(items) != len(identities) or not items or batch_size < 1:
        raise ValueError("Embedding inputs must be nonempty, aligned, and have a positive batch size.")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    batches = []
    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        key = digest_bytes(json_bytes({"items": identities[start:start + batch_size],
                                       "kind": kind, "protocol": protocol}))
        target = cache_dir / f"{key}.npy"
        # Reference batches can be shared by independent evaluations.
        with (cache_dir / f"{key}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if target.exists():
                features = np.load(target, allow_pickle=False)
                unit_features(features, len(chunk))
                if not np.allclose(np.linalg.norm(features, axis=1), 1, atol=1e-5):
                    raise ValueError(f"Cache contains unnormalized CLIP embeddings: {target}")
            else:
                features = unit_features(encode(chunk), len(chunk))
                temporary = target.with_suffix(".npy.tmp")
                with temporary.open("wb") as file:
                    np.save(file, features, allow_pickle=False)
                temporary.replace(target)
        batches.append(features)
    return np.concatenate(batches)


def save_embedding_archive(path, features, references, **extra):
    """Every NPZ contains its own row IDs; no pickle is needed to read it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as file:
        np.savez_compressed(file, embeddings=features,
                            base_prompt_ids=np.asarray([int(r["base_prompt_id"]) for r in references]),
                            sample_ids=np.asarray([r["sample_id"] for r in references]), **extra)
    temporary.replace(path)


def linear_statistics(x, y):
    """OLS with intercept; constant inputs have undefined correlation/R²."""
    from scipy.stats import spearmanr

    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.ndim != 1 or x.shape != y.shape or len(x) < 2 or not np.isfinite([x, y]).all():
        raise ValueError("Regression needs at least two finite paired distances.")
    dx, dy = x - x.mean(), y - y.mean()
    sxx, syy = float(dx @ dx), float(dy @ dy)
    slope = float(dx @ dy / sxx) if sxx > 0 else None
    intercept = float(y.mean() - slope * x.mean()) if slope is not None else None
    varying = sxx > 0 and syy > 0
    pearson = float(np.clip(dx @ dy / np.sqrt(sxx * syy), -1, 1)) if varying else None
    residual = y - (slope * x + intercept) if slope is not None else dy
    return {"n": len(x), "slope": slope, "intercept": intercept,
            "pearson_r": pearson, "spearman_rho": float(spearmanr(x, y).statistic) if varying else None,
            "r_squared": pearson ** 2 if varying else None,
            "residual_rmse": float(np.sqrt(np.mean(residual ** 2))),
            "image_distance_mean": float(x.mean()), "caption_distance_mean": float(y.mean())}
