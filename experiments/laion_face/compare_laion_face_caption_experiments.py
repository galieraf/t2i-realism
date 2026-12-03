#!/usr/bin/env python3
"""Compare saved LAION/BLIP FID/KID and k-NN scores; no inference or generation."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from blip_caption_data import DEFAULT_NAME, reference_identity
from laion_face_experiment import (
    DEFAULT_EXPERIMENT, MODELS, ROOT, atomic_json, csv_bytes, directory_lock,
    load_experiment, project_path, read_csv, sha256_file,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-reference", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--blip-reference", type=Path, default=ROOT / "data" / DEFAULT_NAME)
    parser.add_argument("--original-results", type=Path, default=ROOT / "outputs/laion_face_keep1k_v1/512")
    parser.add_argument("--blip-results", type=Path, default=ROOT / "outputs" / DEFAULT_NAME / "512")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / DEFAULT_NAME / "comparison")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args(argv)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare_score_rows(original, blip, metrics, n_reference):
    """Compare collection metrics; reject unpaired conditions and unequal sample sets."""
    def index(rows):
        result = {}
        for row in rows:
            key = (row["model"], row["modifier_name"], int(row.get("k", 0)))
            if key in result:
                raise ValueError(f"Duplicate score condition: {key}")
            if int(row["n_real"]) != n_reference or int(row["n_generated"]) != n_reference:
                raise ValueError("Comparison requires the same complete reference/generated ID sets; "
                                 "filtered or missing-image results need a separately matched protocol.")
            result[key] = row
        if not result:
            raise ValueError("Empty score table.")
        return result

    left, right = index(original), index(blip)
    if set(left) != set(right):
        raise ValueError("Original and BLIP score conditions/k do not match.")
    results = []
    for (model, modifier, k), row in sorted(left.items()):
        baseline = (model, "none", k)
        if baseline not in left:
            raise ValueError(f"Missing baseline for {model}, k={k}")
        for metric in metrics:
            a, b, base_a, base_b = (float(item[metric]) for item in
                                    (row, right[(model, modifier, k)], left[baseline], right[baseline]))
            if not all(math.isfinite(value) for value in (a, b, base_a, base_b)):
                raise ValueError(f"Non-finite {metric} score.")
            results.append({"metric": metric, "model": model, "modifier_name": modifier, "k": k or "",
                            "original": a, "blip": b, "caption_delta": b - a,
                            "original_modifier_delta": a - base_a, "blip_modifier_delta": b - base_b,
                            "interaction_delta": (b - base_b) - (a - base_a),
                            "better_direction": "higher" if metric in {"precision", "recall"} else "lower",
                            "n_real": n_reference, "n_generated": n_reference})
    return results


def validate_run(config, reference, expected_model=None):
    run = Path(config["generated_dir"])
    if (config["selection_sha256"] != sha256_file(reference / "selection.json")
            or config["reference_metadata_sha256"] != sha256_file(reference / "metadata.csv")
            or config["generated_run_config_sha256"] != sha256_file(run / "run_config.json")
            or config["generated_metadata_sha256"] != sha256_file(run / "metadata.csv")):
        raise ValueError("Saved FID inputs no longer match the frozen experiment/run manifests.")
    generation = read_json(run / "run_config.json")
    if generation["selection_sha256"] != config["selection_sha256"]:
        raise ValueError("Generation selection differs from FID reference.")
    if expected_model is not None and generation["generator"] != expected_model:
        raise ValueError("FID folder contains a different generator.")
    return generation


def generation_settings(config):
    keys = ("generator", "model", "width", "height", "seed_offset", "batch_size", "num_inference_steps",
            "guidance_scale", "dtype", "model_cpu_offload", "safety_checker", "package_versions",
            "generator_script_sha256")
    return {key: config.get(key) for key in keys}


def plot_scores(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    data = pd.DataFrame(rows)
    with plt.rc_context({"font.size": 9}):
        for (metric, k), group in data.groupby(["metric", "k"], dropna=False, sort=True):
            categories = ["none"] + sorted(set(group.modifier_name) - {"none"})
            models = sorted(group.model.unique())
            fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
            for model in models:
                part = group[group.model == model].set_index("modifier_name").loc[categories]
                label = model.split("/")[-1]
                axes[0].plot(categories, part.caption_delta, marker="o", label=label)
                axes[1].plot(categories, part.interaction_delta, marker="o", label=label)
            for ax, title in zip(axes, ("Caption change: BLIP − LAION", "Change in modifier effect")):
                ax.axhline(0, color="0.5", lw=0.8)
                ax.set(title=title, ylabel=metric)
                ax.tick_params(axis="x", rotation=65)
                ax.grid(alpha=0.2)
            axes[0].legend(fontsize=8)
            suffix = f"_k{k}" if k != "" else ""
            for extension in ("png", "pdf"):
                fig.savefig(output / f"{metric}{suffix}_comparison.{extension}", dpi=180)
            plt.close(fig)


def compare(args):
    original_ref, blip_ref, original_out, blip_out, output = map(project_path, (
        args.original_reference, args.blip_reference, args.original_results, args.blip_results, args.output_dir))
    _, original_rows, original_prompts = load_experiment(original_ref)
    selected, blip_rows, _ = load_experiment(blip_ref)
    if (selected.get("caption_provenance", {}).get("parent_selection_sha256")
            != sha256_file(original_ref / "selection.json")
            or reference_identity(original_rows) != reference_identity(blip_rows)):
        raise ValueError("BLIP experiment is not derived from this original photo selection.")
    n = len(original_rows)
    categories = {prompt["modifier_name"] for prompt in original_prompts}
    results, manifests = [], {}
    fid_runs = [set(), set()]
    evaluated_models = set()
    for generator in MODELS:
        paths = [root / generator / "config.json" for root in (original_out, blip_out)]
        configs = [read_json(p) for p in paths]
        for hashes, config in zip(fid_runs, configs):
            hashes.add(config["generated_run_config_sha256"])
        old_run, new_run = [validate_run(c, r, generator) for c, r in zip(configs, (original_ref, blip_ref))]
        evaluated_models.add(old_run["model"])
        if generation_settings(old_run) != generation_settings(new_run):
            raise ValueError(f"Generation settings differ for {generator}.")
        compared_keys = ("protocol", "preprocessing", "fid_calculation", "kid_seed", "kid_subsets",
                         "kid_subset_size", "retained_base_prompt_ids")
        if any(configs[0][key] != configs[1][key] for key in compared_keys):
            raise ValueError(f"FID/KID protocols or retained IDs differ for {generator}.")
        score_paths = [root / generator / "scores.csv" for root in (original_out, blip_out)]
        tables = [read_csv(p) for p in score_paths]
        expected = {(old_run["model"], category) for category in categories}
        if any({(row["model"], row["modifier_name"]) for row in table} != expected for table in tables):
            raise ValueError(f"Incomplete or unexpected FID score conditions for {generator}.")
        results.extend(compare_score_rows(*tables, ("fid", "kid"), n))
        for path in paths + score_paths:
            manifests[str(path.resolve())] = sha256_file(path)
    pr_paths = [root / "precision_recall/run_config.json" for root in (original_out, blip_out)]
    pr = [read_json(p) for p in pr_paths]
    for config, reference, expected_runs in zip(pr, (original_ref, blip_ref), fid_runs):
        if config["selection_sha256"] != sha256_file(reference / "selection.json"):
            raise ValueError("Precision/recall uses a different reference selection.")
        if {run["run_config_sha256"] for run in config["generation_runs"]} != expected_runs:
            raise ValueError("Precision/recall and FID must evaluate the same generation runs.")
        for run in config["generation_runs"]:
            directory = Path(run["directory"])
            if (run["run_config_sha256"] != sha256_file(directory / "run_config.json")
                    or run["metadata_sha256"] != sha256_file(directory / "metadata.csv")):
                raise ValueError("Precision/recall generation manifests changed.")
    for key in ("feature_protocol", "k", "distance", "distance_computation", "boundary", "self_neighbor"):
        if pr[0][key] != pr[1][key]:
            raise ValueError(f"Precision/recall protocols differ: {key}")
    score_paths = [root / "precision_recall/scores.csv" for root in (original_out, blip_out)]
    tables = [read_csv(p) for p in score_paths]
    expected = {(model, category, k) for model in evaluated_models for category in categories for k in pr[0]["k"]}
    if any({(row["model"], row["modifier_name"], int(row["k"])) for row in table} != expected for table in tables):
        raise ValueError("Incomplete or unexpected precision/recall score conditions.")
    results.extend(compare_score_rows(*tables, ("precision", "recall"), n))
    for path in pr_paths + score_paths:
        manifests[str(path.resolve())] = sha256_file(path)
    config = {"schema_version": 1, "original_selection_sha256": sha256_file(original_ref / "selection.json"),
              "blip_selection_sha256": sha256_file(blip_ref / "selection.json"), "inputs_sha256": manifests,
              "n_reference": n, "caption_delta": "BLIP - LAION",
              "interaction_delta": "(BLIP modifier - BLIP baseline) - (LAION modifier - LAION baseline)",
              "clip_policy": "Plot only G_new vs real and G_new vs BLIP caption; no crossed-caption distances."}
    print(f"Validated comparison: {len(results)} metric/condition rows; {n} identical real photographs.")
    if args.dry_run:
        return results
    protected = [original_ref.resolve(), blip_ref.resolve(), original_out.resolve(), blip_out.resolve()]
    if any(output.resolve() == p or output.resolve().is_relative_to(p) for p in protected):
        raise ValueError("Comparison output overlaps an input experiment/results directory.")
    with directory_lock(output, ".comparison.lock"):
        path = output / "run_config.json"
        if path.exists() and read_json(path) != config:
            raise ValueError("Comparison inputs changed; use a new --output-dir.")
        atomic_json(path, config)
        temporary = output / "scores.csv.tmp"
        temporary.write_bytes(csv_bytes(results))
        temporary.replace(output / "scores.csv")
        if not args.no_plots:
            plot_scores(results, output)
    return results


if __name__ == "__main__":
    compare(parse_args())
