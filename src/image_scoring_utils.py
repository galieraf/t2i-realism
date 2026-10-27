"""Shared metadata, resumable scoring and paired reports for evaluation notebooks."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

PAIR_KEYS = ["generator", "model", "base_prompt_id", "seed", "split"]
IMAGE_SCORE_COLUMNS = ["generator", "model", "image_path", "base_prompt_id", "seed", "modifier_name"]
HPS_PROMPT_MODES = {"hps_full_prompt": "full_prompt", "hps_base_prompt": "base_prompt"}
TEXT_PROMPT_MODES = {
    **HPS_PROMPT_MODES,
    "clip_sim_full": "full_prompt", "clip_sim_base": "base_prompt",
    **{f"m3_{aspect}_{mode}": mode
       for aspect in ("quality", "correspondence", "authenticity")
       for mode in ("full_prompt", "base_prompt")},
}
REQUIRED = ["image_path", "prompt_id", "seed", "split", "base_prompt_id",
            "modifier_name", "modifier_text", "base_prompt", "prompt", "model"]


def _add_prompt_mode_label(ax, metric):
    """Use the same compact mode badge for CLIP, HPSv3 and M3 figures."""
    mode = TEXT_PROMPT_MODES.get(metric)
    if mode:
        ax.text(0.98, 0.03, mode.replace("_", " ").capitalize(),
                transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))


def load_metadata(project_root, generated_root, generators=None, splits=None,
                  max_base_prompts=None):
    """Read all generator manifests; retain entire base-prompt groups when limiting."""
    project_root, generated_root = Path(project_root), Path(generated_root)
    paths = ([generated_root / name / "metadata.csv" for name in generators]
             if generators is not None else sorted(generated_root.glob("*/metadata.csv")))
    if not paths:
        raise FileNotFoundError(f"No */metadata.csv under {generated_root}")
    frames = []
    for path in paths:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        missing = set(REQUIRED) - set(frame.columns)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        if frame.empty:
            raise ValueError(f"{path}: empty metadata")
        for column in set(REQUIRED) - {"modifier_text"}:
            if frame[column].str.strip().eq("").any():
                raise ValueError(f"{path}: empty {column}")
        for column in ["prompt_id", "base_prompt_id", "seed"]:
            if not frame[column].str.fullmatch(r"\d+").all():
                raise ValueError(f"{path}: invalid {column}")
            frame[column] = frame[column].astype("int64")
        frame["generator"] = path.parent.name
        frame["metadata_path"] = str(path.resolve())
        frame["has_modifier"] = frame.modifier_name.ne("none")
        if splits is not None:
            frame = frame[frame.split.isin(splits)].copy()
        if frame.empty:
            raise ValueError(f"{path}: no rows after split selection")
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    if max_base_prompts is not None:
        if max_base_prompts < 1:
            raise ValueError("max_base_prompts must be positive or None")
        selected = sorted(data.base_prompt_id.unique())[:max_base_prompts]
        data = data[data.base_prompt_id.isin(selected)].copy()
    if data.duplicated(PAIR_KEYS + ["modifier_name"]).any():
        raise ValueError("Duplicate generator/model/base_prompt_id/seed/split/modifier pair")
    if data.duplicated(["generator", "image_path"]).any():
        raise ValueError("One image appears more than once in metadata")
    for column, keys in [("base_prompt", ["base_prompt_id"]),
                         ("split", ["base_prompt_id"]),
                         ("prompt", ["prompt_id"])]:
        if data.groupby(keys)[column].nunique().gt(1).any():
            raise ValueError(f"Inconsistent {column} across generators or variants")
    baseline = data.loc[~data.has_modifier]
    if baseline.prompt.ne(baseline.base_prompt).any():
        raise ValueError("The 'none' prompt must equal base_prompt")
    paired = data.merge(baseline[PAIR_KEYS], on=PAIR_KEYS, how="left", indicator=True,
                        validate="many_to_one")
    if paired._merge.ne("both").any():
        raise ValueError("Some images have no baseline with the same generator/model/base/seed/split")

    # Relative paths in this repository are relative to the metadata directory.
    resolved, fingerprints = [], []
    for row in tqdm(data.itertuples(index=False), total=len(data), desc="Check image paths"):
        image = Path(row.image_path).expanduser()
        if not image.is_absolute():
            candidates = [Path(row.metadata_path).parent / image, project_root / image]
            image = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
        if not image.is_file():
            raise FileNotFoundError(f"Missing image: {image}")
        image = image.resolve()
        stat = image.stat()
        resolved.append(str(image))
        # Changed image or metadata invalidates its cached scores.
        payload = {column: getattr(row, column) for column in REQUIRED}
        payload.update(generator=row.generator, size=stat.st_size, mtime_ns=stat.st_mtime_ns)
        fingerprints.append(hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest())
    data["resolved_image_path"] = resolved
    data["sample_key"] = fingerprints
    return data.sort_values(PAIR_KEYS + ["modifier_name"]).reset_index(drop=True)


def package_versions(names):
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def score_dataset(data, scorer, score_columns, output_dir, config, batch_size=16,
                  export_scores=True):
    """scorer(batch DataFrame) -> {column: sequence}; append one durable batch at a time.

    Stop on any error; prior batches survive. Config and file fingerprints prevent
    silently reusing scores for another metric, prompt protocol or modified image.
    Use one notebook process per output directory. Set export_scores=False for
    intermediate passes that will be combined into a single per-image report.
    """
    if batch_size < 1 or data.empty:
        raise ValueError("Positive batch_size and nonempty data required")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(json.dumps({**config, "score_columns": list(score_columns)}, sort_keys=True))
    # Older HPSv3 notebooks stored a report-only choice in the inference config.
    # Paired report selection does not change either per-image score column.
    if config.get("scorer") == "hpsv3":
        config.pop("paired_protocol", None)
    config_path = output_dir / "run_config.json"
    cache_path = output_dir / "scores.jsonl"
    if config_path.exists():
        saved_config = json.loads(config_path.read_text())
        inference_config = saved_config.copy()
        if inference_config.get("scorer") == "hpsv3":
            inference_config.pop("paired_protocol", None)
            # Reuse the full-prompt column when dropping the old extra HPS pass.
            # Every actual inference setting must still match below. This is one-way:
            # a full-only cache cannot supply base-prompt scores when switching back.
            if (config.get("scorer") == "hpsv3"
                    and config.get("text_protocols") == ["prompt"]
                    and config.get("score_columns") == ["hps_full_prompt"]
                    and inference_config.get("text_protocols") == ["prompt", "base_prompt"]
                    and inference_config.get("score_columns") == ["hps_full_prompt", "hps_base_prompt"]):
                inference_config["text_protocols"] = ["prompt"]
                inference_config["score_columns"] = ["hps_full_prompt"]
        if inference_config != config:
            raise ValueError("Scoring config changed: choose a new OUTPUT_DIR")
        if saved_config != config:
            config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    else:
        if cache_path.exists():
            raise ValueError("Cache without run_config.json: choose a new OUTPUT_DIR")
        config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    cache = {}
    if cache_path.exists():
        # Discard only an incomplete final line after an interrupted append.
        with cache_path.open("rb+") as stream:
            while True:
                start = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    stream.truncate(start)
                    break
                record = json.loads(line)
                if not all(math.isfinite(float(record[c])) for c in score_columns):
                    raise ValueError("Nonfinite score in cache")
                cache[record["sample_key"]] = {
                    "sample_key": record["sample_key"],
                    **{column: float(record[column]) for column in score_columns},
                }
    pending = data.loc[~data.sample_key.isin(cache)].copy()
    print(f"Images: {len(data):,}; cached: {len(data) - len(pending):,}; pending: {len(pending):,}")
    # Append avoids rewriting a 100k-row CSV after every batch.
    with cache_path.open("a", encoding="utf-8") as stream:
        for start in tqdm(range(0, len(pending), batch_size), desc="Score batches"):
            batch = pending.iloc[start:start + batch_size]
            values = scorer(batch)
            if set(values) != set(score_columns):
                raise ValueError("Scorer returned unexpected columns")
            if any(len(values[column]) != len(batch) for column in score_columns):
                raise ValueError("Scorer must return one score per image")
            records = []
            for index, key in enumerate(batch.sample_key):
                record = {"sample_key": key}
                record.update({column: float(values[column][index]) for column in score_columns})
                if not all(math.isfinite(record[column]) for column in score_columns):
                    raise ValueError(f"Nonfinite score: {key}")
                records.append(record)
            for record in records:
                stream.write(json.dumps(record) + "\n")
                cache[record["sample_key"]] = record
            stream.flush()
    scores = pd.DataFrame([cache[key] for key in data.sample_key])
    result = data.merge(scores, on="sample_key", validate="one_to_one")
    if export_scores:
        result[IMAGE_SCORE_COLUMNS + list(score_columns)].to_csv(
            output_dir / "per_image_scores.csv", index=False)
    return result


def save_reports(scored, score_columns, paired_score_columns, output_dir, export_scores=True):
    """Save per-image scores and two summary tables pooled across all splits.

    A difference is always modified minus its own baseline, in the original score
    units. Each selected metric/prompt protocol gets its own difference statistics.
    Accept both the full scoring DataFrame and the compact saved per-image CSV.
    Set export_scores=False to preserve an existing per-image CSV with extra metadata.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    score_columns = list(score_columns)
    paired_score_columns = list(paired_score_columns)
    if not set(paired_score_columns).issubset(score_columns):
        raise ValueError("Paired score columns must be included in score_columns")
    if not score_columns or scored.empty:
        raise ValueError("Nonempty scores and score_columns are required")
    data = scored[IMAGE_SCORE_COLUMNS + score_columns].copy()
    for column in score_columns:
        data[column] = pd.to_numeric(data[column], errors="raise")
        if not data[column].map(math.isfinite).all():
            raise ValueError(f"Nonfinite scores in {column}")

    pair_keys = ["generator", "model", "base_prompt_id", "seed"]
    if data.duplicated(pair_keys + ["modifier_name"]).any():
        raise ValueError("Duplicate generator/model/base_prompt_id/seed/modifier pair")
    group_keys = ["generator", "model", "modifier_name", "metric"]
    means = (
        data.melt(id_vars=IMAGE_SCORE_COLUMNS, value_vars=score_columns,
                  var_name="metric", value_name="score")
        .groupby(group_keys, as_index=False, dropna=False)
        .agg(count=("score", "size"), mean_score=("score", "mean"),
             median_score=("score", "median"), std_score=("score", "std"),
             min_score=("score", "min"), max_score=("score", "max"))
    )

    is_baseline = data.modifier_name.eq("none")
    deltas = []
    for column in paired_score_columns:
        baseline = data.loc[is_baseline, pair_keys + [column]].rename(
            columns={column: "baseline_score"})
        modified = data.loc[~is_baseline, pair_keys + ["modifier_name", column]].rename(
            columns={column: "modified_score"})
        paired = modified.merge(baseline, on=pair_keys, how="left", validate="many_to_one")
        if paired.baseline_score.isna().any():
            raise ValueError("Missing baseline score in paired report")
        paired["metric"] = column
        paired["delta"] = paired.modified_score - paired.baseline_score
        deltas.append(paired[group_keys + ["delta"]])
    if deltas:
        paired_data = pd.concat(deltas, ignore_index=True)
        # All current scorers are higher-is-better. Ties are exact equality.
        paired_data["win"] = paired_data.delta.gt(0)
        paired_data["tie"] = paired_data.delta.eq(0)
        mean_deltas = (
            paired_data
            .groupby(group_keys, as_index=False, dropna=False)
            .agg(pair_count=("delta", "size"), mean_delta=("delta", "mean"),
                 median_delta=("delta", "median"), std_delta=("delta", "std"),
                 win_rate=("win", "mean"), tie_rate=("tie", "mean"))
        )
    else:
        mean_deltas = pd.DataFrame(columns=group_keys + [
            "pair_count", "mean_delta", "median_delta", "std_delta", "win_rate", "tie_rate"])

    if export_scores:
        data.to_csv(output_dir / "per_image_scores.csv", index=False)
    means.to_csv(output_dir / "mean_scores.csv", index=False)
    mean_deltas.to_csv(output_dir / "mean_deltas.csv", index=False)
    return means, mean_deltas


def paired_score_deltas(scored, score_columns):
    """Return individual modified-minus-none differences, matching model/base/seed.

    Uses the compact per-image CSV as well as the full scoring DataFrame.
    Extra baseline images do not enter the distribution unless a modifier matches.
    """
    columns = list(score_columns)
    if not columns or len(set(columns)) != len(columns) or scored.empty:
        raise ValueError("Nonempty data and distinct score columns are required")
    data = scored[IMAGE_SCORE_COLUMNS + columns].copy()
    keys = ["generator", "model", "base_prompt_id", "seed"]
    if data.duplicated(keys + ["modifier_name"]).any():
        raise ValueError("Duplicate generator/model/base_prompt_id/seed/modifier pair")
    for column in columns:
        data[column] = pd.to_numeric(data[column], errors="raise")
        if not data[column].map(math.isfinite).all():
            raise ValueError(f"Nonfinite scores in {column}")
    baseline = data.loc[data.modifier_name.eq("none")]
    modified = data.loc[data.modifier_name.ne("none")]
    frames = []
    for column in columns:
        reference = baseline[keys + ["image_path", column]].rename(
            columns={"image_path": "baseline_image_path", column: "baseline_score"})
        pairs = modified[IMAGE_SCORE_COLUMNS + [column]].rename(
            columns={column: "modified_score"}).merge(
                reference, on=keys, how="left", validate="many_to_one")
        if pairs.baseline_score.isna().any():
            raise ValueError("Missing baseline score in paired distribution")
        pairs["metric"] = column
        pairs["delta"] = pairs.modified_score - pairs.baseline_score
        if not pairs.delta.map(math.isfinite).all():
            raise ValueError(f"Nonfinite deltas in {column}")
        frames.append(pairs)
    return pd.concat(frames, ignore_index=True)


def _paired_plot_titles(model, metric):
    prompt_mode = TEXT_PROMPT_MODES.get(metric)
    model_title = {
        "black-forest-labs/FLUX.2-klein-9B": "FLUX.2 klein 9B",
        "CompVis/stable-diffusion-v1-4": "Stable Diffusion 1.4",
        "stabilityai/stable-diffusion-3.5-medium": "Stable Diffusion 3.5 Medium",
    }.get(model, str(model).rsplit("/", 1)[-1])
    metric_title = {"aesthetic_score": "LAION aesthetic score",
                    "clip_sim_full": "CLIP cosine similarity",
                    "clip_sim_base": "CLIP cosine similarity",
                    "hps_full_prompt": "HPS v3 score",
                    "hps_base_prompt": "HPS v3 score"}.get(
        metric, str(metric).replace("_", " ").capitalize())
    if str(metric).startswith("m3_") and prompt_mode:
        aspect = str(metric)[3:-(len(prompt_mode) + 1)]
        metric_title = f"M3-AGIQA {aspect} score"
    return model_title, metric_title


def save_delta_distribution_plots(scored, score_columns, output_dir, bins=30, dpi=300):
    """Save one paired-delta histogram per generator/model/metric/modifier.

    PNG and PDF figures use relative frequency (pairs per bin, summing to 100%),
    zero and mean markers, and statistics computed from these exact pairs.
    Bin edges and both axes are shared across categories within a model/metric;
    the x range is symmetric about zero. All selected splits are pooled.
    Returns PNG paths. No inference, source metadata, or summary CSV is needed.
    """
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter
    from urllib.parse import quote

    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
        raise ValueError("bins must be a positive integer")
    paired = paired_score_deltas(scored, score_columns)
    paths = []
    for (generator, model, metric), group in paired.groupby(
            ["generator", "model", "metric"], sort=True):
        extent = float(group.delta.abs().max())
        extent = extent * 1.05 if extent else 0.5
        edges = np.linspace(-extent, extent, bins + 1)
        categories = []
        for category, pairs in group.groupby("modifier_name", sort=True):
            counts, _ = np.histogram(pairs.delta.to_numpy(), bins=edges)
            percentages = counts * (100.0 / len(pairs))
            categories.append((category, pairs, percentages))
        ymax = max(values.max() for _, _, values in categories) * 1.15
        folder = Path(output_dir) / "plots"
        prompt_mode = TEXT_PROMPT_MODES.get(metric)
        if prompt_mode:
            folder /= prompt_mode
        for label, value in [("generator", generator), ("model", model), ("metric", metric)]:
            folder /= f"{label}={quote(str(value), safe='')}"
        folder /= "deltas"
        folder.mkdir(parents=True, exist_ok=True)
        model_title, metric_title = _paired_plot_titles(model, metric)
        for category, pairs, percentages in categories:
            fig = Figure(figsize=(7, 4.5), layout="constrained")
            FigureCanvasAgg(fig)
            ax = fig.subplots()
            title = str(category).replace("_", " ").capitalize()
            ax.set_title(f"{model_title} — {title} vs no modifier")
            ax.stairs(percentages, edges, fill=True, alpha=0.55, color="#2874A6")
            ax.axvline(0, color="#333333", linewidth=1.2, label="No change")
            mean = pairs.delta.mean()
            ax.axvline(mean, color="#D47721", linestyle="--", linewidth=1.6,
                       label="Mean Δ")
            ax.set_xlim(edges[0], edges[-1])
            ax.set_ylim(0, ymax)
            ax.set_xlabel(f"Δ {metric_title} (modifier − baseline)")
            ax.set_ylabel("Pairs per bin (%)")
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
            _add_prompt_mode_label(ax, metric)
            ax.legend(loc="upper left", fontsize=9)
            ax.text(0.98, 0.97,
                    f"Mean Δ: {mean:+.3f}\nMedian Δ: {pairs.delta.median():+.3f}\n"
                    f"Positive Δ: {pairs.delta.gt(0).mean():.1%}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=9,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))
            path = folder / f"{quote(str(category), safe='')}.png"
            try:
                fig.savefig(path, dpi=dpi)
                fig.savefig(path.with_suffix(".pdf"))
                paths.append(path)
            finally:
                fig.clear()
    return paths


def save_distribution_plots(scored, score_columns, output_dir, bins=30, dpi=160,
                            standalone=False):
    """Save category and full-baseline histogram grids for each generator/model/metric.

    All splits are pooled. Every histogram sums to 100%, using the same bin edges
    and axes within a generator/model/metric. Each overlay uses every available
    none score and every score in that category, without prompt-ID or seed matching.
    Read either score_dataset's result or the compact per_image_scores.csv.
    Return PNG paths; no model imports, notebook execution, or GUI backend needed.
    With standalone=True, export one PNG and PDF per category and one per
    modifier/baseline overlay, with readable labels and no sample counts.
    """
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter
    from urllib.parse import quote

    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
        raise ValueError("bins must be a positive integer")
    columns = list(score_columns)
    if not columns or len(set(columns)) != len(columns) or scored.empty:
        raise ValueError("Nonempty data and distinct score columns are required")
    data = scored[IMAGE_SCORE_COLUMNS + columns].copy()
    for column in columns:
        data[column] = pd.to_numeric(data[column], errors="raise")
        if not data[column].map(math.isfinite).all():
            raise ValueError(f"Nonfinite scores in {column}")
    if data.duplicated(["generator", "model", "image_path"]).any():
        raise ValueError("Duplicate image in score distributions")
    for identity, group in data.groupby(["generator", "model"], sort=True):
        if not group.modifier_name.eq("none").any():
            raise ValueError(f"No 'none' baseline images for distribution comparison: {identity}")

    def percentages(values, edges):
        counts, _ = np.histogram(values, bins=edges)
        return counts * (100.0 / len(values))

    def new_grid(count, title, edges, ymax):
        ncols = min(3, count)
        nrows = math.ceil(count / ncols)
        fig = Figure(figsize=(5 * ncols, 3.6 * nrows + 0.6), layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(nrows, ncols, squeeze=False).ravel()
        fig.suptitle(title, fontsize=12)
        for ax in axes[:count]:
            ax.set_xlim(edges[0], edges[-1])
            ax.set_ylim(0, ymax)
            ax.set_xlabel("Score (higher is better)")
            ax.set_ylabel("Images per bin (%)")
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
        for ax in axes[count:]:
            ax.set_visible(False)
        return fig, axes

    paths = []
    for (generator, model), group in data.groupby(["generator", "model"], sort=True):
        categories = sorted(group.modifier_name.unique(), key=lambda name: (name != "none", name))
        modifiers = [name for name in categories if name != "none"]
        for metric in columns:
            edges = np.histogram_bin_edges(group[metric].to_numpy(dtype=float), bins=bins)
            histograms = {}
            for name in categories:
                values = group.loc[group.modifier_name.eq(name), metric]
                histograms[name] = (percentages(values, edges), len(values))
            # One scale across both grids makes categories and overlays directly comparable.
            peaks = [values.max() for values, _ in histograms.values()]
            ymax = max(peaks) * 1.15
            folder = Path(output_dir) / "plots"
            prompt_mode = TEXT_PROMPT_MODES.get(metric) if standalone else None
            aspect = None
            if prompt_mode:
                folder /= prompt_mode
            if standalone and str(metric).startswith("m3_"):
                for mode in ("full_prompt", "base_prompt"):
                    if str(metric).endswith("_" + mode):
                        prompt_mode = mode
                        aspect = str(metric)[3:-(len(mode) + 1)]
                        break
            for label, value in [("generator", generator), ("model", model), ("metric", metric)]:
                folder /= f"{label}={quote(str(value), safe='')}"
            folder.mkdir(parents=True, exist_ok=True)
            title = f"{generator} | {model}\n{metric}"

            if standalone:
                model_title = {
                    "black-forest-labs/FLUX.2-klein-9B": "FLUX.2 klein 9B",
                    "CompVis/stable-diffusion-v1-4": "Stable Diffusion 1.4",
                    "stabilityai/stable-diffusion-3.5-medium": "Stable Diffusion 3.5 Medium",
                }.get(model, str(model).rsplit("/", 1)[-1])
                metric_title = {"aesthetic_score": "LAION aesthetic score",
                                "clip_sim_full": "CLIP cosine similarity",
                                "clip_sim_base": "CLIP cosine similarity",
                                "fg_iaa_score": "FG-IAA score",
                                "hps_full_prompt": "HPS v3 score",
                                "hps_base_prompt": "HPS v3 score"}.get(
                    metric, str(metric).replace("_", " ").capitalize())
                if aspect:
                    metric_title = f"M3-AGIQA {aspect} score"

                def category_title(name):
                    return "No modifier" if name == "none" else str(name).replace("_", " ").capitalize()

                def new_figure(label):
                    fig = Figure(figsize=(7, 4.5), layout="constrained")
                    FigureCanvasAgg(fig)
                    ax = fig.subplots()
                    ax.set_title(f"{model_title} — {label}")
                    ax.set_xlabel(metric_title)
                    ax.set_ylabel("Images per bin (%)")
                    ax.set_xlim(edges[0], edges[-1])
                    ax.set_ylim(0, ymax)
                    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
                    ax.grid(axis="y", alpha=0.2)
                    ax.set_axisbelow(True)
                    _add_prompt_mode_label(ax, metric)
                    return fig, ax

                def export_figure(fig, subfolder, name):
                    destination = folder / subfolder
                    destination.mkdir(parents=True, exist_ok=True)
                    path = destination / f"{quote(str(name), safe='')}.png"
                    try:
                        fig.savefig(path, dpi=dpi)
                        fig.savefig(path.with_suffix(".pdf"))
                        paths.append(path)
                    finally:
                        fig.clear()

                for name in categories:
                    fig, ax = new_figure(category_title(name))
                    color = "#2874A6" if name == "none" else "#D47721"
                    ax.stairs(histograms[name][0], edges, fill=True, alpha=0.55, color=color)
                    export_figure(fig, "by_category", name)

                for name in modifiers:
                    fig, ax = new_figure(f"No modifier vs {category_title(name)}")
                    for heights, color, label in [
                        (histograms["none"][0], "#2874A6", "No modifier"),
                        (histograms[name][0], "#D47721", category_title(name)),
                    ]:
                        ax.stairs(heights, edges, fill=True, alpha=0.22, color=color)
                        ax.stairs(heights, edges, linewidth=1.6, color=color, label=label)
                    ax.legend(fontsize=9, loc="upper right")
                    export_figure(fig, "vs_baseline", name)
                continue

            fig, axes = new_grid(len(categories), "Score distributions\n" + title, edges, ymax)
            try:
                for ax, name in zip(axes, categories):
                    heights, size = histograms[name]
                    color = "#2874A6" if name == "none" else "#D47721"
                    ax.stairs(heights, edges, fill=True, alpha=0.55, color=color)
                    label = "none (no modifier)" if name == "none" else name
                    ax.set_title(f"{label}\nn = {size:,}", fontsize=10)
                path = folder / "by_category.png"
                fig.savefig(path, dpi=dpi)
                paths.append(path)
            finally:
                fig.clear()

            if modifiers:
                fig, axes = new_grid(len(modifiers), "Full-category distribution comparisons\n" + title,
                                     edges, ymax)
                try:
                    for ax, name in zip(axes, modifiers):
                        base, baseline_size = histograms["none"]
                        mod, size = histograms[name]
                        for heights, color, label in [
                            (base, "#2874A6", "none (all baseline images)"),
                            (mod, "#D47721", name),
                        ]:
                            ax.stairs(heights, edges, fill=True, alpha=0.22, color=color)
                            ax.stairs(heights, edges, linewidth=1.6, color=color, label=label)
                        ax.set_title(f"none vs {name}\nnone: n = {baseline_size:,} | category: n = {size:,}",
                                     fontsize=10)
                        ax.legend(fontsize=8, loc="upper right")
                    path = folder / "vs_baseline.png"
                    fig.savefig(path, dpi=dpi)
                    paths.append(path)
                finally:
                    fig.clear()
    return paths


def render_paired_scatter(pairs, limits, path, title, metric_title, dpi=300, metric=None):
    """Render exact saved pairs with equal axes and an identity reference line."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(6.5, 6.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.set_title(title)
    ax.scatter(pairs.baseline_score, pairs.modified_score, s=7, alpha=.25,
               color="#2874A6", edgecolors="none", rasterized=True)
    ax.plot(limits, limits, color="#333333", linestyle="--", linewidth=1.2,
            label="No change (y = x)")
    ax.set(xlim=limits, ylim=limits, xlabel=f"{metric_title} — no modifier",
           ylabel=f"{metric_title} — with modifier")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=.2)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=9)
    delta = pairs.modified_score - pairs.baseline_score
    ax.text(.98, .97,
            f"Mean Δ: {delta.mean():+.3f}\nMedian Δ: {delta.median():+.3f}\n"
            f"Positive Δ: {delta.gt(0).mean():.1%}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(facecolor="white", edgecolor="none", alpha=.85))
    if metric:
        _add_prompt_mode_label(ax, metric)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(path, dpi=dpi)
        fig.savefig(path.with_suffix(".pdf"))
    finally:
        fig.clear()


def paired_scatter_limits(pairs):
    """Common limits for both coordinates, including constant-score data."""
    low = float(pairs[["baseline_score", "modified_score"]].min().min())
    high = float(pairs[["baseline_score", "modified_score"]].max().max())
    margin = (high - low) * .05 if high > low else .5
    return low - margin, high + margin


def save_paired_scatter_plots(scored, score_columns, output_dir, dpi=300):
    """Save PNG/PDF scatters beside deltas/, sharing limits across modifiers."""
    from urllib.parse import quote

    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi < 1:
        raise ValueError("dpi must be a positive integer")
    paired = paired_score_deltas(scored, score_columns)
    paths = []
    for (generator, model, metric), group in paired.groupby(
            ["generator", "model", "metric"], sort=True):
        limits = paired_scatter_limits(group)
        folder = Path(output_dir) / "plots"
        prompt_mode = TEXT_PROMPT_MODES.get(metric)
        if prompt_mode:
            folder /= prompt_mode
        for label, value in [("generator", generator), ("model", model), ("metric", metric)]:
            folder /= f"{label}={quote(str(value), safe='')}"
        model_title, metric_title = _paired_plot_titles(model, metric)
        for modifier, pairs in group.groupby("modifier_name", sort=True):
            path = folder / "scatter" / f"{quote(str(modifier), safe='')}.png"
            category = str(modifier).replace("_", " ").capitalize()
            render_paired_scatter(pairs, limits, path,
                                  f"{model_title} — {category} vs no modifier",
                                  metric_title, dpi=dpi, metric=metric)
            paths.append(path)
    return paths
