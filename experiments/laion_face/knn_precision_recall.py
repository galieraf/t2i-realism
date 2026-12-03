"""Collection-level k-NN precision/recall (Kynkaanniemi et al., NeurIPS 2019).

Distances are evaluated in float64, in bounded two-dimensional blocks. Squared
Euclidean distances are compared with squared radii; this gives the same closed
hyperspheres as Euclidean distances, without taking unnecessary square roots.
"""
from __future__ import annotations

import math
import numbers

import numpy as np
from scipy.spatial.distance import cdist


def validate_features(features):
    features = np.asarray(features)
    if (features.ndim != 2 or min(features.shape, default=0) < 1
            or features.dtype.kind not in "fiu" or not np.isfinite(features).all()):
        raise ValueError("Features must be a nonempty finite real matrix.")
    return features


def validate_ks(ks, count):
    ks = tuple(ks)
    if (not ks or any(isinstance(k, bool) or not isinstance(k, numbers.Integral)
                      or not 1 <= k < count for k in ks) or len(set(ks)) != len(ks)):
        raise ValueError(f"Unique integer k values must satisfy 1 <= k < {count}.")
    return ks


def validate_chunk_size(chunk_size):
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, numbers.Integral) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer.")


def squared_distances(left, right):
    # cdist avoids the cancellation of ||x||² - 2xy + ||y||² near zero.
    distances = cdist(left, right, metric="sqeuclidean")
    if not np.isfinite(distances).all():
        raise ValueError("Non-finite squared Euclidean distances.")
    return distances


def knn_squared_radii(features, ks=(3,), chunk_size=256):
    """Return (n, len(ks)) radii²; exclude only the point's own row index.

    Other rows at zero distance remain valid neighbors, including exact copies.
    Working distance storage is O(chunk_size² + chunk_size * max(ks)).
    """
    features = validate_features(features)
    ks = validate_ks(ks, len(features))
    validate_chunk_size(chunk_size)
    largest = max(ks)
    result = np.empty((len(features), len(ks)), dtype=np.float64)
    for start in range(0, len(features), chunk_size):
        end = min(start + chunk_size, len(features))
        nearest = np.full((end - start, largest), np.inf)
        for other in range(0, len(features), chunk_size):
            other_end = min(other + chunk_size, len(features))
            distances = squared_distances(features[start:end], features[other:other_end])
            diagonal = np.arange(max(start, other), min(end, other_end))
            distances[diagonal - start, diagonal - other] = np.inf
            candidates = np.concatenate((nearest, distances), axis=1)
            nearest = np.partition(candidates, largest - 1, axis=1)[:, :largest]
        nearest.sort(axis=1)
        result[start:end] = nearest[:, np.asarray(ks) - 1]
    return result


def precision_recall(real, generated, ks=(3,), chunk_size=256, real_radii=None):
    """Evaluate entire collections; row pairing is deliberately not used."""
    real, generated = validate_features(real), validate_features(generated)
    if real.shape[1] != generated.shape[1]:
        raise ValueError("Real and generated feature dimensions differ.")
    ks = validate_ks(ks, min(len(real), len(generated)))
    validate_chunk_size(chunk_size)
    if real_radii is None:
        real_radii = knn_squared_radii(real, ks, chunk_size)
    real_radii = np.asarray(real_radii)
    if (real_radii.shape != (len(real), len(ks)) or not np.isfinite(real_radii).all()
            or np.any(real_radii < 0)):
        raise ValueError("Invalid real squared radii.")
    generated_radii = knn_squared_radii(generated, ks, chunk_size)
    precision_hits = np.zeros((len(generated), len(ks)), dtype=bool)
    recall_hits = np.zeros((len(real), len(ks)), dtype=bool)
    for start in range(0, len(generated), chunk_size):
        end = min(start + chunk_size, len(generated))
        for other in range(0, len(real), chunk_size):
            other_end = min(other + chunk_size, len(real))
            distances = squared_distances(generated[start:end], real[other:other_end])
            # Iterate k rather than allocating a chunk_size² * len(ks) tensor.
            for column in range(len(ks)):
                precision_hits[start:end, column] |= np.any(
                    distances <= real_radii[None, other:other_end, column], axis=1)
                recall_hits[other:other_end, column] |= np.any(
                    distances <= generated_radii[start:end, None, column], axis=0)
    return {int(k): {"precision": float(precision_hits[:, column].mean()),
                     "recall": float(recall_hits[:, column].mean())}
            for column, k in enumerate(ks)}


def paired_subsamples(real, features, ids, baselines, ks=(3,), repeats=100,
                      fraction=0.8, seed=42, chunk_size=256):
    """Repeated generated-ID subsamples; the full real reference stays fixed.

    The same IDs are selected without replacement for EVERY condition in each
    repeat. Generated manifolds are rebuilt each time. Quantiles describe
    sensitivity at a smaller sample size, not confidence intervals or new data.
    """
    real = validate_features(real)
    validate_chunk_size(chunk_size)
    if set(features) != set(ids) or set(features) != set(baselines) or not features:
        raise ValueError("Features, IDs and baseline mappings must cover the same conditions.")
    if (isinstance(repeats, bool) or not isinstance(repeats, numbers.Integral) or repeats < 1
            or not math.isfinite(fraction) or not 0 < fraction <= 1):
        raise ValueError("Positive repeats and 0 < fraction <= 1 are required.")
    indices = {}
    for condition, matrix in features.items():
        matrix = validate_features(matrix)
        if matrix.shape != (len(ids[condition]), real.shape[1]):
            raise ValueError(f"Feature/ID shape mismatch: {condition}")
        if len(set(ids[condition])) != len(ids[condition]):
            raise ValueError(f"Duplicate paired IDs: {condition}")
        if baselines[condition] not in features:
            raise ValueError(f"Missing paired baseline: {condition}")
        indices[condition] = {identity: index for index, identity in enumerate(ids[condition])}
    common = sorted(set.intersection(*(set(values) for values in ids.values())))
    size = math.floor(len(common) * fraction)
    ks = validate_ks(ks, min(len(real), size))
    radii = knn_squared_radii(real, ks, chunk_size)
    rng = np.random.default_rng(seed)
    draws, rows = [], []
    for repeat in range(repeats):
        selected = sorted(rng.choice(common, size=size, replace=False).tolist())
        draws.append({"repeat": repeat, "base_prompt_ids": selected})
        scores = {}
        for condition in sorted(features):
            subset = features[condition][[indices[condition][identity] for identity in selected]]
            scores[condition] = precision_recall(real, subset, ks, chunk_size, radii)
        for condition in sorted(features):
            for k in ks:
                score = scores[condition][k]
                baseline = scores[baselines[condition]][k]
                rows.append({"repeat": repeat, "condition": condition, "k": int(k),
                             "n_real": len(real), "n_generated": size, **score,
                             "delta_precision": score["precision"] - baseline["precision"],
                             "delta_recall": score["recall"] - baseline["recall"]})
    summaries = []
    for condition in sorted(features):
        for k in ks:
            subset = [row for row in rows if row["condition"] == condition and row["k"] == k]
            summary = {"condition": condition, "k": int(k), "repeats": repeats,
                       "n_common_ids": len(common), "n_generated": size, "n_real": len(real)}
            for name in ("precision", "recall", "delta_precision", "delta_recall"):
                for label, value in zip(("q05", "median", "q95"),
                                        np.quantile([row[name] for row in subset], [0.05, 0.5, 0.95])):
                    summary[f"{name}_{label}"] = float(value)
            summaries.append(summary)
    return {"method": "paired subsampling without replacement; fixed full real reference",
            "interpretation": "stability at reduced generated sample size; not confidence intervals",
            "seed": seed, "fraction": fraction, "common_base_prompt_ids": common,
            "draws": draws, "scores": rows, "summary": summaries}
