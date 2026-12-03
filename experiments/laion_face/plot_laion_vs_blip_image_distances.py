#!/usr/bin/env python3
"""Compare saved real-to-generated CLIP image distances for LAION vs BLIP captions.

X = d(real photo, generation from original LAION caption).
Y = d(the same real photo, generation from BLIP caption).
No text embeddings, image decoding, model loading, or inference are needed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from clip_distance_utils import linear_statistics
from compare_laion_face_caption_experiments import generation_settings
from laion_face_experiment import ROOT, atomic_json, directory_lock, project_path, sha256_file
from plot_laion_face_clip_distances import GROUP, safe_name

DISTANCE = "distance_generated_real_image"
X = "distance_real_to_laion_generation"
Y = "distance_real_to_blip_generation"
KEY = [*GROUP, "base_prompt_id", "sample_id", "prompt_id", "seed"]
DEFAULT_LAION = ROOT / "outputs/laion_face_keep1k_v1/512/clip_distances"
DEFAULT_BLIP = ROOT / "outputs/laion_face_keep1k_blip_base_v1/512/clip_distances"
DEFAULT_OUTPUT = ROOT / "reports/clip_laion_vs_blip"
MODEL_TITLES = {
    "black-forest-labs/FLUX.2-klein-9B": "FLUX.2 klein 9B",
    "CompVis/stable-diffusion-v1-4": "Stable Diffusion 1.4",
    "stabilityai/stable-diffusion-3.5-medium": "Stable Diffusion 3.5 Medium",
}


def load_saved_branch(root, source):
    config = json.loads((root / "run_config.json").read_text())
    if config.get("caption_source", "laion") != source:
        raise ValueError(f"Expected {source} results: {root}")
    data = pd.read_csv(root / "per_image_distances.csv", keep_default_na=False, dtype={"sample_id": str})
    required = {*KEY, DISTANCE}
    if missing := required - set(data):
        raise ValueError(f"Missing columns in {source}: {sorted(missing)}")
    if data.empty or data[list(required)].isna().any().any() or data[list(required)].eq("").any().any():
        raise ValueError(f"Empty/incomplete {source} distance table.")
    if "caption_source" in data and not data.caption_source.eq(source).all():
        raise ValueError(f"Mixed or incorrect caption sources in {source} table.")
    for column in ("base_prompt_id", "prompt_id", "seed"):
        data[column] = pd.to_numeric(data[column], errors="raise")
        if not np.isfinite(data[column]).all() or not data[column].mod(1).eq(0).all():
            raise ValueError(f"Invalid integer {column} in {source} table.")
        data[column] = data[column].astype("int64")
    data[DISTANCE] = pd.to_numeric(data[DISTANCE], errors="raise")
    if not np.isfinite(data[DISTANCE]).all() or not data[DISTANCE].between(0, 2).all():
        raise ValueError(f"Invalid cosine image distances in {source} table.")
    if data.duplicated([*GROUP, "base_prompt_id"]).any():
        raise ValueError(f"Duplicate reference ID within a {source} generator/category.")

    with np.load(root / "embeddings/real_images.npz", allow_pickle=False) as archive:
        ids, samples, features = (archive[name] for name in ("base_prompt_ids", "sample_ids", "embeddings"))
    if (ids.ndim != 1 or samples.shape != ids.shape or len(ids) < 2
            or len(set(ids.tolist())) != len(ids) or len(set(samples.tolist())) != len(ids)
            or not np.issubdtype(ids.dtype, np.integer)):
        raise ValueError(f"Invalid reference IDs in {source} archive.")
    if (features.ndim != 2 or features.shape[0] != len(ids) or features.shape[1] == 0
            or not np.isfinite(features).all()
            or not np.allclose(np.linalg.norm(features, axis=1), 1, atol=1e-5)):
        raise ValueError(f"Invalid normalized reference embeddings in {source} archive.")
    order = np.argsort(ids)
    ids, samples, features = ids[order], samples[order].astype(str), features[order]
    if sorted(config["base_prompt_ids"]) != ids.tolist():
        raise ValueError(f"Reference archive differs from the {source} run configuration.")
    identity = dict(zip(ids.tolist(), samples.tolist()))
    if set(data.base_prompt_id) != set(identity) or not data.sample_id.eq(data.base_prompt_id.map(identity)).all():
        raise ValueError(f"Photo identities differ between {source} CSV and reference archive.")
    categories = set(data.modifier_name)
    for key, group in data.groupby(GROUP):
        if set(group.base_prompt_id) != set(identity):
            raise ValueError(f"Incomplete reference coverage in {source}/{key}.")
    for key, group in data.groupby(["generator", "model"]):
        if set(group.modifier_name) != categories:
            raise ValueError(f"Incomplete category coverage in {source}/{key}.")
    return config, data, (ids, samples, features)


def pair_branches(laion, blip):
    """Join complete conditions by identity and seed, never by current row order."""
    columns = [*KEY, DISTANCE, "safety_status", "generated_image_path"]
    parts = []
    for data, source, target in ((laion, "laion", X), (blip, "blip", Y)):
        part = data[[column for column in columns if column in data]].copy()
        part = part.rename(columns={DISTANCE: target,
                                    "safety_status": f"{source}_safety_status",
                                    "generated_image_path": f"{source}_generated_image_path"})
        parts.append(part)
    paired = parts[0].merge(parts[1], on=KEY, how="outer", validate="one_to_one", indicator=True)
    if not paired._merge.eq("both").all():
        raise ValueError("LAION and BLIP conditions, reference IDs, prompt IDs, or seeds differ.")
    paired = paired.drop(columns="_merge").sort_values(KEY).reset_index(drop=True)
    paired["blip_minus_laion"] = paired[Y] - paired[X]
    return paired


def generation_manifests(config, data):
    settings, hashes = {}, {}
    for run in config["runs"]:
        path = Path(run["directory"]) / "run_config.json"
        if sha256_file(path) != run["run_config_sha256"]:
            raise ValueError(f"Saved generation settings changed: {path}")
        value = json.loads(path.read_text())
        if run["generator"] in settings:
            raise ValueError("Duplicate generation run label in CLIP configuration.")
        settings[run["generator"]] = generation_settings(value)
        hashes[str(path)] = run["run_config_sha256"]
    if set(settings) != set(data.generator):
        raise ValueError("Generation run labels differ from the saved distance table.")
    return settings, hashes


def write_plots(paired, output, dpi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    values = paired[[X, Y]].to_numpy()
    low, high = float(values.min()), float(values.max())
    margin = (high - low) * .05 if high > low else .05
    limits = (max(0, low - margin), min(2, high + margin))
    summaries, index = [], []
    with plt.rc_context({"font.size": 10}), PdfPages(output / "all_scatter_plots.pdf") as book:
        for (generator, model, category), group in paired.groupby(GROUP, sort=True):
            x, y = group[X].to_numpy(), group[Y].to_numpy()
            delta = y - x
            stats = linear_statistics(x, y)
            stats["laion_distance_mean"] = stats.pop("image_distance_mean")
            stats["blip_distance_mean"] = stats.pop("caption_distance_mean")
            tied = np.isclose(delta, 0, atol=1e-7, rtol=0)
            stats.update(mean_blip_minus_laion=float(delta.mean()), median_blip_minus_laion=float(np.median(delta)),
                         blip_closer_fraction=float(np.mean((delta < 0) & ~tied)),
                         laion_closer_fraction=float(np.mean((delta > 0) & ~tied)), tie_fraction=float(tied.mean()))
            blocked = np.zeros(len(group), dtype=bool)
            for source in ("laion", "blip"):
                column = f"{source}_safety_status"
                if column in group:
                    blocked |= group[column].isin(["blocked", "legacy_black"]).to_numpy()
            summaries.append(dict(zip(GROUP, (generator, model, category))) | stats |
                             {"n_blocked_or_suspected": int(blocked.sum())})
            fig, ax = plt.subplots(figsize=(6.5, 6.5), layout="constrained")
            ax.scatter(x[~blocked], y[~blocked], s=10, alpha=.65, color="#2874A6",
                       edgecolors="none", rasterized=True)
            if blocked.any():
                ax.scatter(x[blocked], y[blocked], s=24, marker="x", color="tab:orange",
                           label="Blocked / legacy black in either branch")
            ax.plot(limits, limits, color="#333333", linestyle="--", linewidth=1.2,
                    label="Equal distance (y = x)")
            annotation = (f"Mean Δ (BLIP − LAION): {stats['mean_blip_minus_laion']:+.3f}\n"
                          f"Median Δ: {stats['median_blip_minus_laion']:+.3f}\n"
                          f"BLIP closer: {stats['blip_closer_fraction']:.1%}")
            ax.text(.98, .97, annotation, transform=ax.transAxes, ha="right", va="top", fontsize=9,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85})
            model_title = MODEL_TITLES.get(model, str(model).rsplit("/", 1)[-1])
            category_title = "No modifier" if category == "none" else str(category).replace("_", " ").capitalize()
            ax.set(xlabel="CLIP distance to real photo — LAION generation",
                   ylabel="CLIP distance to real photo — BLIP generation",
                   title=f"{model_title} — {category_title}",
                   xlim=limits, ylim=limits)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(alpha=.2)
            ax.set_axisbelow(True)
            ax.legend(loc="upper left", fontsize=9)
            folder = output / safe_name(generator) / safe_name(model)
            folder.mkdir(parents=True, exist_ok=True)
            stem = f"{safe_name(category)}_scatter"
            for extension in ("png", "pdf"):
                fig.savefig(folder / f"{stem}.{extension}", dpi=dpi)
            book.savefig(fig)
            plt.close(fig)
            index.append(dict(zip(GROUP, (generator, model, category))) |
                         {extension: str((folder / f"{stem}.{extension}").relative_to(output))
                          for extension in ("png", "pdf")})
    pd.DataFrame(summaries).to_csv(output / "summary.csv", index=False)
    pd.DataFrame(index).to_csv(output / "plot_index.csv", index=False)
    return summaries


def build_comparison(laion_dir, blip_dir, output_dir, dpi=300, dry_run=False):
    laion_dir, blip_dir, output = map(project_path, (laion_dir, blip_dir, output_dir))
    a, left, real_a = load_saved_branch(laion_dir, "laion")
    b, right, real_b = load_saved_branch(blip_dir, "blip")
    # Evaluator hashes changed to support BLIP; inference settings must still match.
    protocols = [{key: value for key, value in config["protocol"].items() if key != "implementation_sha256"}
                 for config in (a, b)]
    required = {"model", "checkpoint_sha256", "preprocessing", "precision"}
    if not required.issubset(protocols[0]) or protocols[0] != protocols[1] or a["distance"] != b["distance"]:
        raise ValueError("LAION and BLIP CLIP feature/distance protocols differ.")
    if (not np.array_equal(real_a[0], real_b[0]) or not np.array_equal(real_a[1], real_b[1])
            or real_a[2].shape != real_b[2].shape or not np.allclose(real_a[2], real_b[2], atol=1e-6, rtol=0)):
        raise ValueError("LAION and BLIP must use the same real-photo embeddings and IDs.")
    paired = pair_branches(left, right)
    settings_a, hashes_a = generation_manifests(a, left)
    settings_b, hashes_b = generation_manifests(b, right)
    if settings_a != settings_b:
        raise ValueError("Generation settings differ between LAION and BLIP branches.")
    config = {"schema_version": 1, "x": X, "y": Y, "distance": a["distance"],
              "n_reference": len(real_a[0]), "n_pairs": len(paired), "protocol": protocols[0],
              "safety_policy": "retain all pairs; mark any branch blocked/legacy-black; include in statistics",
              "tie_absolute_tolerance": 1e-7, "generation_settings": settings_a,
              "inputs_sha256": {str(root / name): sha256_file(root / name)
                                for root in (laion_dir, blip_dir) for name in
                                ("run_config.json", "per_image_distances.csv", "embeddings/real_images.npz")},
              "generation_configs_sha256": hashes_a | hashes_b}
    print(f"Validated {len(paired)} matched pairs across {paired.groupby(GROUP).ngroups} groups; "
          f"{len(real_a[0])} identical real-photo embeddings. No model inference.")
    if dry_run:
        return paired, []
    if any(output.resolve() == root.resolve() or output.resolve().is_relative_to(root.resolve())
           for root in (laion_dir, blip_dir)):
        raise ValueError("Comparison output must be separate from both CLIP input directories.")
    if dpi < 1:
        raise ValueError("DPI must be positive.")
    with directory_lock(output, ".image_distance_comparison.lock"):
        path = output / "run_config.json"
        if path.exists() and json.loads(path.read_text()) != config:
            raise ValueError("Comparison inputs changed; use a new --output-dir.")
        atomic_json(path, config)
        paired.to_csv(output / "paired_distances.csv", index=False)
        summary = write_plots(paired, output, dpi)
        (output / "README.md").write_text(
            "# LAION vs BLIP: paired CLIP image distances\n\n"
            "Each point uses the same real photograph, generator, modifier, and seed.\n"
            "X: distance from the real photo to the generation from its original LAION caption.\n"
            "Y: distance from the same real photo to the generation from its BLIP caption.\n\n"
            "Below y=x: BLIP generation is closer. Above y=x: LAION generation is closer.\n"
            "The dashed line is y=x (equal distance); no regression line is drawn.\n"
            "Plot style matches the paired scatter plots in outputs/image_scores.\n"
            "Only Mean delta, Median delta, and BLIP closer appear in the plot annotation.\n"
            "Sample counts, Pearson r, Spearman rho, and R² remain available in summary.csv.\n"
            "BLIP closer is the fraction of pairs with Y<X (ties use absolute tolerance 1e-7).\n"
            "Mean delta is BLIP minus LAION distance: negative means closer with BLIP.\n"
            "Median delta is the median of the paired BLIP minus LAION differences, "
            "which is less sensitive to extreme differences.\n"
            "All samples, including marked blocked/legacy-black images, enter the statistics.\n"
            "Closeness in CLIP image space does not directly measure photorealism.\n\n"
            "See all_scatter_plots.pdf, plot_index.csv, paired_distances.csv, and summary.csv.\n"
            "All results use saved distances and features; no models were loaded.\n", encoding="utf-8")
    print(f"Saved {len(summary)} PNG/PDF scatter plots, combined PDF, paired CSV, and summary: {output}")
    return paired, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--laion-dir", type=Path, default=DEFAULT_LAION)
    parser.add_argument("--blip-dir", type=Path, default=DEFAULT_BLIP)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--dry-run", action="store_true", help="Validate saved inputs without writing plots")
    args = parser.parse_args()
    build_comparison(args.laion_dir, args.blip_dir, args.output_dir, args.dpi, args.dry_run)


if __name__ == "__main__":
    main()
