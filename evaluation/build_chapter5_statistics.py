"""Build Chapter 5 statistics from the saved v3 evaluation exports."""

import argparse
import csv
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
GENERATORS = ("SD1.4_prompt_v3", "SD3.5_prompt_v3", "FLUX.2_klein_9B_prompt_v3")
METRICS = {
    "laion-image-only": ("LAION", "laion_aesthetic_v1", "aesthetic_score"),
    "hpsv3-full": ("HPS", "hps_v3/base_prompt", "hps_base_prompt"),
    "fg-iaa-pairwise": ("FGA", "fg_iaa/pairwise", None),
    "m3-quality-full": ("M3-Q", "m3_agiqa/base_prompt/quality/{generator}", "m3_quality_base_prompt"),
    "m3-authenticity-full": ("M3-A", "m3_agiqa/base_prompt/authenticity/{generator}", "m3_authenticity_base_prompt"),
    "clip-full": ("CLIP", "clip_correspondence/base_prompt", "clip_sim_base"),
    "m3-correspondence-full": ("M3-C", "m3_agiqa/base_prompt/correspondence/{generator}", "m3_correspondence_base_prompt"),
}
MODIFIERS = (
    "detail_quality", "lighting", "photographic_style",
    "human_anatomy", "filename_cue", "photographic_imperfections",
)
SCENES = 1000
SEEDS = 5


def require(condition, message):
    if not condition:
        raise ValueError(message)


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        yield from csv.DictReader(file)


def load_scores(source, folder, column, image_manifest):
    pairwise = column is None
    filename = "per_pair_scores.csv" if pairwise else "per_image_scores.csv"
    paths = {source / folder.format(generator=generator) / filename for generator in GENERATORS}
    scores = defaultdict(dict)
    pair_ids = set()
    for path in sorted(paths):
        for row in csv_rows(path):
            generator, modifier = row["generator"], row["modifier_name"]
            scene, seed = int(row["base_prompt_id"]), int(row["seed"])
            key = scene, seed
            group = scores[generator, modifier]
            require(key not in group, f"{path}: duplicate {generator}, {modifier}, {key}")
            image_key = generator, modifier, key
            if pairwise:
                pair_id = row["pair_id"]
                require(pair_id and pair_id not in pair_ids, f"{path}: invalid or duplicate pair ID {pair_id}")
                pair_ids.add(pair_id)
                require(
                    (row["model"], row["modified_image_path"]) == image_manifest.get(image_key)
                    and (row["model"], row["baseline_image_path"]) == image_manifest.get((generator, "none", key)),
                    f"{path}: mismatched FGAesQ image paths for {image_key}",
                )
                baseline, modified = float(row["baseline_score"]), float(row["modified_score"])
                require(modified - baseline == float(row["delta"]), f"{path}: inconsistent delta for {image_key}")
                group[key] = baseline, modified
            else:
                image = row["model"], row["image_path"]
                require(all(image), f"{path}: missing image identity for {image_key}")
                require(image == image_manifest.get(image_key), f"{path}: mismatched image path for {image_key}")
                group[key] = float(row[column])
    categories = list(MODIFIERS) if pairwise else ["none", *MODIFIERS]
    require(set(scores) == {(g, m) for g in GENERATORS for m in categories}, f"{folder}: unexpected score groups")
    expected = {(scene, scene + 1000 * (j + 1)) for scene in range(SCENES) for j in range(SEEDS)}
    for group, values in scores.items():
        require(values.keys() == expected, f"{folder}: missing or unexpected scene/seed keys for {group}")
        numbers = (score for pair in values.values() for score in pair) if pairwise else values.values()
        require(all(map(isfinite, numbers)), f"{folder}: non-finite score for {group}")
    return scores


def calculate(source):
    # Use the CLIP export as the common image manifest for all metrics.
    clip_folder = METRICS["clip-full"][1]
    manifest = {}
    seen_images = set()
    for row in csv_rows(source / clip_folder / "per_image_scores.csv"):
        key = row["generator"], row["modifier_name"], (int(row["base_prompt_id"]), int(row["seed"]))
        image_id = row["generator"], row["image_path"]
        require(key not in manifest and image_id not in seen_images, f"Duplicate CLIP image identity: {key}")
        manifest[key] = row["model"], row["image_path"]
        seen_images.add(image_id)

    results = {}
    for metric, (abbrev, folder, column) in METRICS.items():
        scores = load_scores(source, folder, column, manifest)
        reference_filename = "pair_summary.csv" if column is None else "mean_deltas.csv"
        reference_paths = {source / folder.format(generator=g) / reference_filename for g in GENERATORS}
        previous = {}
        for path in sorted(reference_paths):
            for row in csv_rows(path):
                if column is not None and row["metric"] != column:
                    continue
                key = row["generator"], row["modifier_name"]
                require(key not in previous, f"{path}: duplicate summary for {key}")
                previous[key] = row

        for generator in GENERATORS:
            if column is None:
                pairs = {m: scores[generator, m] for m in MODIFIERS}
                reference = [baseline for values in pairs.values() for baseline, _ in values.values()]
            else:
                baseline_scores = scores[generator, "none"]
                reference = list(baseline_scores.values())
                pairs = {
                    m: {key: (baseline, scores[generator, m][key]) for key, baseline in baseline_scores.items()}
                    for m in ["none", *MODIFIERS]
                }
            baseline_reference_mean = mean(reference)
            baseline_sd = stdev(reference)
            require(isfinite(baseline_sd) and baseline_sd > 0, f"Invalid baseline SD: {generator}, {metric}")

            for modifier, observations in pairs.items():
                scene_deltas = defaultdict(list)
                wins = ties = 0
                for (scene, _seed), (baseline, modified) in observations.items():
                    delta = modified - baseline
                    scene_deltas[scene].append(delta)
                    wins += delta > 0
                    ties += delta == 0
                scene_means = [mean(deltas) for deltas in scene_deltas.values()]
                mean_delta = mean(scene_means)
                scene_sd = stdev(scene_means)
                n_pairs = len(observations)
                if modifier != "none":
                    old = previous.get((generator, modifier))
                    require(old is not None, f"Missing summary: {generator}, {metric}, {modifier}")
                    require(int(old["pair_count"]) == n_pairs, f"Previous pair count differs: {generator}, {metric}, {modifier}")
                    require(
                        isclose(mean_delta, float(old["mean_delta"]), rel_tol=0, abs_tol=1e-12),
                        f"Previous mean delta differs: {generator}, {metric}, {modifier}",
                    )
                results[generator, metric, modifier] = {
                    "generator": generator, "metric": abbrev, "modifier": modifier,
                    "n_scenes": len(scene_means), "seeds_per_scene": SEEDS, "n_pairs": n_pairs,
                    "baseline_mean": mean(b for b, _ in observations.values()),
                    "modified_mean": mean(m for _, m in observations.values()),
                    "mean_delta": mean_delta, "scene_sd": scene_sd,
                    "baseline_reference_n": len(reference),
                    "baseline_reference_mean": baseline_reference_mean, "baseline_sd": baseline_sd,
                    "standardized_mean_change": mean_delta / baseline_sd,
                    "standardized_scene_sd": scene_sd / baseline_sd,
                    "wins": wins, "ties": ties, "losses": n_pairs - wins - ties,
                    "win_rate_percent": 100 * (wins + 0.5 * ties) / n_pairs,
                }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=ROOT / "outputs/image_scores_prompt_v3",
                        help="Directory with full v3 evaluation exports")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/chapter5",
                        help="Directory for the statistics CSV")
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    results = calculate(args.scores)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "automated_evaluation_statistics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(next(iter(results.values()))))
        writer.writeheader()
        writer.writerows(results.values())
    comparisons = sum(modifier != "none" for _, _, modifier in results)
    print(f"Verified {comparisons} modifier comparisons against the saved summaries. CSV: {csv_path}")


if __name__ == "__main__":
    main()
