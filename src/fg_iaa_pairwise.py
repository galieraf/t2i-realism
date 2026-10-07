"""Pair manifests and reports for FGAesQ; solo reports remain independent."""
import hashlib
import json
import math

import pandas as pd

from image_scoring_utils import PAIR_KEYS

PAIR_SCORE_COLUMNS = ["modified_score", "baseline_score"]
PAIR_REPORT_COLUMNS = PAIR_KEYS + [
    "modifier_name", "modified_image_path", "baseline_image_path",
    "pair_id", "patch_seed", "modified_score", "baseline_score", "delta",
]


def build_pairs(data, patch_seed):
    """Match each modifier to its baseline, including split and generation seed.

    The stable sampling seed depends on identity, while the cache key also depends
    on both image fingerprints. A changed baseline invalidates all its pairs.
    """
    if data.duplicated(PAIR_KEYS + ["modifier_name"]).any():
        raise ValueError("Duplicate image identity in pair manifest")
    baseline = data.loc[data.modifier_name.eq("none"), PAIR_KEYS + [
        "image_path", "resolved_image_path", "sample_key"]].rename(columns={
            "image_path": "baseline_image_path",
            "resolved_image_path": "baseline_resolved_image_path",
            "sample_key": "baseline_sample_key",
        })
    modified = data.loc[data.modifier_name.ne("none")].rename(columns={
        "image_path": "modified_image_path",
        "resolved_image_path": "modified_resolved_image_path",
        "sample_key": "modified_sample_key",
    })
    pairs = modified.merge(baseline, on=PAIR_KEYS, how="left", validate="many_to_one")
    if pairs.empty or pairs.baseline_sample_key.isna().any():
        raise ValueError("Nonempty modifier pairs with matching baselines required")
    identities, seeds, cache_keys = [], [], []
    for row in pairs.itertuples(index=False):
        identity = [int(patch_seed), row.generator, row.model, int(row.base_prompt_id),
                    int(row.seed), row.split, row.modifier_name]
        pair_id = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        identities.append(pair_id)
        seeds.append(int(pair_id[:8], 16))
        cache_keys.append(hashlib.sha256(json.dumps([
            pair_id, row.modified_sample_key, row.baseline_sample_key,
        ]).encode()).hexdigest())
    pairs["pair_id"], pairs["patch_seed"], pairs["sample_key"] = identities, seeds, cache_keys
    return pairs.sort_values(PAIR_KEYS + ["modifier_name"]).reset_index(drop=True)


def save_pair_reports(scored, output_dir):
    """Save raw pair-conditioned scores and summaries pooled across splits."""
    from pathlib import Path

    data = scored.copy()
    if data.empty or data.duplicated(PAIR_KEYS + ["modifier_name"]).any():
        raise ValueError("Nonempty unique pairs required")
    for column in PAIR_SCORE_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="raise")
        if not data[column].map(math.isfinite).all():
            raise ValueError(f"Nonfinite {column}")
    data["delta"] = data.modified_score - data.baseline_score
    data["win"], data["tie"] = data.delta.gt(0), data.delta.eq(0)
    summary = data.groupby(["generator", "model", "modifier_name"], as_index=False).agg(
        pair_count=("delta", "size"), mean_modified_score=("modified_score", "mean"),
        mean_baseline_score=("baseline_score", "mean"), mean_delta=("delta", "mean"),
        median_delta=("delta", "median"), std_delta=("delta", "std"),
        min_delta=("delta", "min"), max_delta=("delta", "max"),
        win_rate=("win", "mean"), tie_rate=("tie", "mean"),
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data[PAIR_REPORT_COLUMNS].to_csv(output_dir / "per_pair_scores.csv", index=False)
    summary.to_csv(output_dir / "pair_summary.csv", index=False)
    return summary


def prepare_similarity_pair(preprocessor, modified, baseline):
    """Official pair algorithm, with errors raised instead of silent fallbacks.

    Caller seeds Python random and restores its state. No upstream pair_id is
    passed: upstream reduces it to just 10,000 seeds and changes global RNGs.
    """
    import numpy as np
    from skimage.metrics import structural_similarity
    from utils.data_utils import image_to_patches, lcm, pad_or_crop

    clip1, clip2, original1, original2 = preprocessor.prepare_dual_tensors(modified, baseline)
    size = preprocessor.scaled_patchsizes[-1]
    aligned1 = pad_or_crop(original1, lcm(preprocessor.scaled_patchsizes))
    aligned2 = pad_or_crop(original2, lcm(preprocessor.scaled_patchsizes))
    overlap_h = min(aligned1.shape[1], aligned2.shape[1])
    patches1 = image_to_patches(aligned1[:, :overlap_h, :], size, size)
    patches2 = image_to_patches(aligned2[:, :overlap_h, :], size, size)
    if not patches1 or not patches2:
        raise ValueError("No overlapping patches for similarity comparison")
    importance = []
    for patch1, patch2 in zip(patches1, patches2):
        p1 = patch1.permute(1, 2, 0).cpu().numpy()
        p2 = patch2.permute(1, 2, 0).cpu().numpy()
        difference = 1 - np.mean([
            structural_similarity(p1[:, :, c], p2[:, :, c], data_range=1.0)
            for c in range(3)
        ])
        if not math.isfinite(difference):
            raise ValueError("Nonfinite SSIM difference")
        importance.append(max(0, min(1, difference)))
    pair_importance = {"overlap_importance": importance}
    for index, aligned in enumerate([aligned1, aligned2], start=1):
        pair_importance[f"img{index}_unique_count"] = (
            len(image_to_patches(aligned[:, overlap_h:, :], size, size))
            if aligned.shape[1] > overlap_h else 0)
    prepared = []
    for index, tensor in enumerate([clip1, clip2]):
        scores, types = preprocessor.apply_pair_importance_to_image(
            pair_importance, is_img1=index == 0)
        preprocessor._current_importance = scores
        preprocessor._current_patch_types = types
        prepared.extend(preprocessor.prepare_patches(tensor))
    return tuple(prepared)
