# Image evaluation

Run commands from the repository root. See the metric guides for
[CLIP](CLIP_CORRESPONDENCE_README.md), [HPSv3](HPSV3_README.md),
[LAION Aesthetic](LAION_AESTHETIC_README.md), and [M3-AGIQA v3](M3_V3_README.md).

## Thesis score tables

```bash
source scripts/load_env.sh
python evaluation/build_score_summary.py
```

The script reads saved scores and writes `score_tables.csv`,
`effects_for_graphs.csv` and `sources.json` under `reports/score_summary/`.
The tables include baseline and modifier means and matched mean changes.
Each generator, metric and protocol is reported separately. Effect selections
use unrounded means.

## Chapter 5 statistics from v3 scores

```bash
source scripts/load_env.sh
python evaluation/build_chapter5_statistics.py
```

The script reads the full v3 evaluation exports from
`outputs/image_scores_prompt_v3/`. Use `--scores DIR` to select another copy of
the exports. It checks the paired image identities and saved mean deltas before
writing `reports/chapter5/automated_evaluation_statistics.csv`. Use
`--output-dir DIR` to change the destination.

The CSV includes standardized mean changes, between-scene standard deviations,
and win rates that give ties half a win.

## M3-AGIQA image scoring

### Python and Slurm jobs (without Jupyter)

`evaluation/evaluate_m3_agiqa.py` runs the notebook pipeline from the command line.
Submit these commands **from the project root** to queue three independent jobs:

```bash
mkdir -p logs
sbatch --job-name=m3_quality jobs/evaluation/evaluate_m3_agiqa.sbatch --aspect quality
sbatch --job-name=m3_correspondence jobs/evaluation/evaluate_m3_agiqa.sbatch --aspect correspondence
sbatch --job-name=m3_authenticity jobs/evaluation/evaluate_m3_agiqa.sbatch --aspect authenticity
```

Each job automatically loads Anaconda3/2024.02-1 and CUDA/12.1.1, activates
`.conda-m3-agiqa`, and starts Python when Slurm assigns a GPU. All three M3
criteria use this same environment, with different model adapters/checkpoints.
Create the environment once with `bash scripts/setup_m3_agiqa_env.sh` if needed.
Defaults are one GPU, four CPUs, 48 GB RAM, 34 hours, partition `amdgpulong` (A100);
override resources with `sbatch` options before the script path. Use a compatible
GPU with at least 24 GB VRAM. MiniCPM and outer autocast use FP16, while the
xLSTM sLSTM CUDA block defaults to BF16; use the A100 partition rather than
the V100 `gpulong` partition. Logs are `logs/m3_agiqa_<jobid>.out` / `.err` under
the submission directory. Create `logs/` before submitting: Slurm opens these
files before running the script. Jobs still wait in the queue but need no manual start.

Results are isolated under `outputs/image_scores/m3_agiqa_jobs/full_prompts/quality/`,
`correspondence/`, and `authenticity/`. Each has the notebook's three CSV reports,
plots, provenance and resumable score cache. Repeat the same command after a
timeout to continue saved progress. Source-checkout initialization is serialized
across jobs; concurrent CLI writers to the same output directory are rejected.
Do not run the notebook against an output directory while a CLI job is using it.
Shared downloaded model files remain under `models/evaluation_cache`.

All notebook selection options are available, for example a small trial:

```bash
sbatch jobs/evaluation/evaluate_m3_agiqa.sbatch --aspect quality \
  --generators SD3.5_prompt_v2 --max-base-prompts 2 \
  --output-dir outputs/image_scores/m3_quality_trial
```

Omit `--aspect` to run all three criteria sequentially in one job (a separate
default output directory named `quality_correspondence_authenticity`).
Use `--prompt-modes full_prompt base_prompt` for both text protocols and a new
`--output-dir` when changing the scoring configuration. Relative CLI paths are
resolved against the project root. `--offline` uses already cached source/weights;
the first online run needs network access on the compute node.

Without an explicit `--output-dir`, full-prompt runs keep the existing paths above.
Full-prompt runs use `outputs/image_scores/m3_agiqa_jobs/full_prompts/<aspect>/`.
Base-prompt runs use `outputs/image_scores/m3_agiqa_jobs/base_prompt/<aspect>/`,
and runs with both modes use `m3_agiqa_jobs/full_prompt_base_prompt/<aspect>/`.
For example, evaluate quality with base prompts without reusing the full-prompt cache:

```bash
sbatch jobs/evaluation/evaluate_m3_agiqa.sbatch --aspect quality --prompt-modes base_prompt
```

Each results directory saves standalone category histograms and baseline overlays
in PNG (300 dpi) and PDF under `plots/full_prompt/` or `plots/base_prompt/`.
These folders contain generator/model/metric folders with `by_category/` and
`vs_baseline/`. Titles omit technical dataset names and sample counts.
Rebuild all existing M3 plots from saved CSVs using the main environment:

```bash
.venv/bin/python evaluation/rebuild_m3_agiqa_plots.py
```

To select one run, add `--output-dir outputs/image_scores/m3_agiqa_jobs/full_prompts/quality`.

Within an existing GPU allocation, run directly using the same environment:

```bash
bash scripts/m3_agiqa_kernel.sh --python evaluation/evaluate_m3_agiqa.py --aspect quality
```

These operations need no GPU and do not download or load models:

```bash
.conda-m3-agiqa/bin/python evaluation/evaluate_m3_agiqa.py --help
.conda-m3-agiqa/bin/python evaluation/evaluate_m3_agiqa.py --aspect quality --dry-run --max-base-prompts 2
.conda-m3-agiqa/bin/python evaluation/evaluate_m3_agiqa.py --aspect quality --rebuild-reports-only
```

`--no-plots` disables PNG export; `--histogram-bins` defaults to 30.
Rebuilding reads the selected output directory's existing `per_image_scores.csv`.

M3 exports paired delta histograms for quality, correspondence and authenticity,
for each explicitly selected prompt mode. Files live under
`plots/full_prompt/` or `plots/base_prompt/`, in the corresponding metric's
`deltas/` folder. Full-prompt figures carry a small `Full prompt` label in the
lower-right corner. The layout matches LAION and HPSv3: zero and mean lines,
with Mean Δ, Median Δ and Positive Δ on the right. Each pair matches generator,
model, base-prompt ID and seed within a single aspect/mode. The y axis is pairs
per bin (%); x is modified minus baseline score. Categories share axes and bins
within each model/aspect/mode. No sample-size or zero-delta annotation is shown.
`--no-plots` disables both ordinary distributions and delta plots.

`rebuild_m3_agiqa_plots.py` searches the results tree and requires both modes
for every model/aspect across the discovered files. Full results may be in
`full_prompts/<aspect>/` and base results in `base_prompt/<aspect>/`; each CSV
is plotted independently using its own baselines. Both-column CSVs also work.
All scores, pairs and mode coverage are checked before any figures are exported.
For an explicit full-only rebuild, pass `--prompt-modes full_prompt`.
Scoring settings and output-directory conventions are unchanged; to compute
both modes, select `--prompt-modes full_prompt base_prompt` (or set the notebook's
`PROMPT_MODES` accordingly) and use a new output directory as required by the
existing scoring configuration checks.

### Notebook

`notebooks/evaluation/evaluate_m3_agiqa.ipynb` scores all generators and modifier categories using
the official quality, correspondence and authenticity checkpoints. Each aspect
gets its own column in `per_image_scores.csv`; `mean_scores.csv` and
`mean_deltas.csv` distinguish aspects through their `metric` column. All splits
are pooled. The summaries include means, medians, sample standard deviations,
score ranges and paired win/tie rates, using the same shared report helper as
the other evaluation notebooks.

By default every image is evaluated with its own generation prompt for all
three aspects (`*_full_prompt`). Paired differences therefore compare both
image and prompt changes. Enable `PROMPT_MODES = ("full_prompt", "base_prompt")`
to also evaluate every variant with the common base prompt; use a new output
directory when changing scoring configuration. Scores use the official [0, 5]
clipping, and different aspects are not averaged into a composite score.

Create the separate environment and Jupyter kernel from a cluster terminal:

```bash
cd ~/projects/t2i-realism
bash scripts/setup_m3_agiqa_env.sh
```

Select **Python (M3-AGIQA)**. The setup installs the authors' core versions
(Python 3.11, torch 2.2.0/cu121, torchvision 0.17.0, transformers 4.44.2,
peft 0.12.0, xlstm 1.0.6) with the inference dependencies in
`requirements-m3-agiqa.txt`. It creates `.conda-m3-agiqa` and uses cluster
modules Anaconda3/2024.02-1 and CUDA/12.1.1, plus Conda GCC/G++ 11.
`scripts/m3_agiqa_kernel.sh` restores those modules when the kernel starts.
It initializes the cluster module system and activates Conda before enabling
strict unset-variable checks, then launches the environment's Python explicitly.
For an already installed environment, check startup and repair only the kernel entry:

```bash
bash scripts/m3_agiqa_kernel.sh --check
bash scripts/m3_agiqa_kernel.sh --register
```

Registration saves a backup of the previous kernel specification. Shut down
the old kernel and select **Python (M3-AGIQA)** again after refreshing Jupyter.
Setup does not load weights or execute the notebook. Inference requires a GPU
allocation; upstream specifies at least 24 GB VRAM and a CUDA toolkit for the
xLSTM extension build. Try `MAX_BASE_PROMPTS = 2` before a full evaluation.

`evaluation/m3_agiqa_utils.py` adapts pinned upstream source in memory: it excludes
unused training imports, loads one model per aspect, validates predictor heads,
and propagates errors instead of recording failed predictions as zero.
Per-image progress is saved to technical JSON logs under `.cache/`; only three
combined result CSVs are exported after the selected passes finish.
The notebook also supports rebuilding reports from saved scores without inference.

## HPSv3 without Jupyter

`evaluation/evaluate_hpsv3.py` runs the same full-prompt and base-prompt scoring as
`notebooks/evaluation/evaluate_hpsv3.ipynb`. Both columns are saved in
`outputs/image_scores/hps_v3/per_image_scores.csv`; summary tables and plots
include both protocols. Existing full-prompt batches are reused, and the new
base-prompt pass resumes from `hps_v3/base_prompt_cache/`. Identical baseline
prompts reuse the full-prompt score. Do not run the notebook and CLI concurrently
against the same output directory.

The prepared Slurm script requests one A100 in `amdgpulong`, 4 CPUs, 48 GB RAM,
and two hours. Submit manually from the project root:

```bash
mkdir -p logs
sbatch jobs/evaluation/evaluate_hpsv3.sbatch
```

The job uses the existing `.venv-hpsv3-py312` via `scripts/kernel_hpsv3.sh`;
it does not install dependencies. A time-limited run can be submitted again
to resume completed scoring batches. Two hours is a job limit, not an estimate
that the entire dataset will finish in that time.

CPU-only validation and report rebuilding (no model downloads):

```bash
.venv/bin/python evaluation/evaluate_hpsv3.py --help
.venv/bin/python evaluation/evaluate_hpsv3.py --dry-run --max-base-prompts 2
.venv/bin/python evaluation/evaluate_hpsv3.py --rebuild-reports-only
```

For a small GPU trial, pass `--max-base-prompts 2` to the sbatch script.
For an existing GPU allocation, run
`bash scripts/kernel_hpsv3.sh --python evaluation/evaluate_hpsv3.py`.
Options include `--generators`, `--splits`, `--batch-size`, `--output-dir`,
`--offline`, and `--no-plots`. Rebuilding requires both full-prompt
and base-prompt scores in the saved CSV; run scoring to completion first.

HPSv3 also exports paired delta distributions by modifier, with the same layout
as LAION (Mean Δ, Median Δ, Positive Δ). Full and base modes have separate
folders under `plots/full_prompt/` and `plots/base_prompt/`, including the score
distributions and `deltas/` figures. Full-prompt figures carry a small `Full prompt`
label in the lower-right corner. Full deltas compare each image against its own generation
prompt; base deltas hold the scene description fixed for the paired images.
The rebuild script requires both score columns in `per_image_scores.csv`
and always builds both modes; missing columns cause an error. Old plots outside
these prompt-mode folders are left in place. To rebuild manually without models:

```bash
.venv/bin/python evaluation/rebuild_hpsv3_plots.py
```

## FG-IAA without Jupyter

`evaluation/evaluate_fg_iaa.py` runs the same solo and pairwise calculations as
`notebooks/evaluation/evaluate_fg_iaa.ipynb`, without reading the notebook at runtime. The default
`--mode both` scores images independently, then compares every modifier with its
matching baseline once in the order `(modified, baseline)`. Pair preprocessing uses
`evaluation/fg_iaa_pairwise.py`; positive delta means the modifier has a higher aesthetic
score. These are aesthetic assessments, not photorealism probabilities.

Solo reports remain in `outputs/image_scores/fg_iaa/`. Pair scores, pair summaries,
and a separate resumable cache are in its `pairwise/` subdirectory. Compatible
notebook caches are reused; model/source hashes, package versions, device and
sampling settings must match. A changed configuration requires a new output folder.
Both image fingerprints enter each pair's cache key. CLI jobs lock their output
folders; do not run the notebook against those folders while a CLI job is running.
Plots are disabled by default. `--save-plots` enables matched score distributions
and delta histograms for the selected modes; `--save-solo-plots` enables only solo
figures. Notebook plotting flags also default to False.

Submit from the project root after preparing `.venv-fg-iaa-py312` using the
notebook installation instructions:

```bash
mkdir -p logs
# Small trial, both protocols:
sbatch jobs/evaluation/evaluate_fg_iaa.sbatch --max-base-prompts 2
# Full dataset, both protocols:
sbatch jobs/evaluation/evaluate_fg_iaa.sbatch
# Only the new pairwise calculation:
sbatch jobs/evaluation/evaluate_fg_iaa.sbatch --mode pairwise
```

The script requests one A100 in `amdgpulong`, 4 CPUs, 48 GB RAM, and 24 hours,
following this repository's cluster configuration. The time limit is not a runtime
estimate; resubmit the same command to resume completed batches. Override resources
with `sbatch` options before the script path. Create `logs/` before submission.
The launcher loads `Python/3.12.3-GCCcore-13.3.0`; it does not install packages.
For an existing GPU allocation:

```bash
bash scripts/kernel_fg_iaa.sh --python evaluation/evaluate_fg_iaa.py --mode pairwise
```

CPU checks and report rebuilding require pandas/tqdm, but no model or GPU:

```bash
.venv/bin/python evaluation/evaluate_fg_iaa.py --help
.venv/bin/python evaluation/evaluate_fg_iaa.py --dry-run --max-base-prompts 2
.venv/bin/python evaluation/evaluate_fg_iaa.py --rebuild-reports-only
.venv/bin/python evaluation/evaluate_fg_iaa.py --mode pairwise --rebuild-reports-only
```

Options include `--generators`, `--splits`, `--batch-size` (default 8),
`--pair-batch-size` (pairs per batch; defaults to batch size), `--patch-seed`,
`--output-dir`, `--pair-output-dir`, `--cache-dir`, `--fg-iaa-repo`,
`--fgaesq-checkpoint`, `--clip-checkpoint`, and `--offline`. CPU inference is
available explicitly with `--device cpu`. Offline inference requires a local
source checkout and cached or explicitly supplied FGAesQ and CLIP checkpoints.

### FG-IAA score and delta plots

When ready, rebuild from saved CSVs without a model or GPU:

```bash
.venv/bin/python evaluation/rebuild_fg_iaa_plots.py --mode both
```

Use `--mode solo` or `--mode pairwise` for one protocol; `--pair-output-dir`
supports a custom pair CSV directory. The script writes PNG and PDF figures under
`outputs/image_scores/fg_iaa/plots/{solo,pairwise}/generator=.../model=.../`:

- `vs_baseline/<modifier>`: modifier and its matching baseline score distributions.
- `deltas/<modifier>`: modified-minus-baseline deltas, with zero, Mean Δ,
  Median Δ, and Positive Δ.
- `scatter/<modifier>`: baseline score on X, modified score on Y, with `y = x`.

Solo overlays exclude unmatched baseline images. Pairwise overlays use baseline
scores from the exact modifier pairs, since the baseline score depends on its
comparison partner. Frequencies sum to 100%. Bins and axes are shared across loaded
modes and modifiers within each generator/model; delta axes are symmetric about
zero. All selected splits are pooled. When plotting one mode alone, shared axes
are computed from that mode alone. Existing older plots are retained.
The notebook's final plotting cell offers the same CSV-based rebuild, disabled
by default. Plotting does not modify scoring caches or require new inference.

## FG-IAA and HPSv3 kernels in cluster Jupyter

For an FG-IAA kernel launched by the cluster Jupyter web portal, register the
module-loading launcher once from the project directory:

```bash
bash scripts/kernel_fg_iaa.sh --check
bash scripts/kernel_fg_iaa.sh --register
```

The launcher loads the cluster Python module through `scripts/load_env.sh` and
activates the existing `.venv-fg-iaa-py312` environment before starting ipykernel. It does not install
model dependencies or load weights. Shut down the old kernel and reselect
**Python (FG-IAA)**; restart the portal Jupyter session if it caches the old
kernel configuration.

HPSv3 uses the same launch procedure with its own existing environment,
`.venv-hpsv3-py312`, and kernel entry **Python (HPSv3)**:

```bash
bash scripts/kernel_hpsv3.sh --check
bash scripts/kernel_hpsv3.sh --register
```

The HPSv3 notebook scores each image once with its actual generation prompt
(`hps_full_prompt`). That is the only HPS score used in the per-image CSV,
summary statistics, paired differences and plots. Existing full-prompt scores
from older two-protocol caches can be reused without repeating inference.

Both launchers preserve the server's GPU allocation and back up the previous
kernel specification when registering the new launcher.

## CLIP correspondence plots

CLIP uses the same score and paired-delta histograms as the other evaluators,
instead of boxplots. Rebuild from the saved scores without a model or GPU:

```bash
.venv/bin/python evaluation/rebuild_clip_correspondence_plots.py
```

PNG (300 dpi) and PDF figures are separated into
`outputs/image_scores/clip_correspondence/plots/full_prompt/` and `base_prompt/`.
Each generator/model/metric folder contains `by_category/`, `vs_baseline/`,
and `deltas/`. Full-prompt figures carry a small `Full prompt` label in the lower-right corner.
Delta plots show modified-minus-baseline cosine similarity, pairing on generator,
model, base-prompt ID and seed. The y axis is pairs per bin (%); the annotations
are Mean Δ, Median Δ and Positive Δ. Bins and axes are shared across categories
within each model/mode. Full and base scores are kept separate.

The saved full score is blank for `none`; for analysis only, its base score is
reused because the baseline's full and base prompts are identical. Missing
modifier scores are rejected. Rebuilding plots preserves the saved scores and
does not modify scoring caches. Old boxplot files remain but are no longer generated.
Use `--bins` and `--output-dir` to customize the rebuild.

`evaluate_clip_correspondence.py` automatically saves these plots after scoring,
unless `--no-plots` is set. Its `--rebuild-reports-only` also writes the shared
`mean_scores.csv` and `mean_deltas.csv`, preserving the original per-image CSV
and `summary.csv` format. `--histogram-bins` controls the bin count (default 30).

## Score distribution plots

All four evaluation notebooks (LAION, HPSv3, FG-IAA and M3-AGIQA) also call
`save_distribution_plots` from `evaluation/image_scoring_utils.py`. For each
generator/model/metric, `OUTPUT_DIR/plots/` contains two PNG grids:
`by_category.png` has separate histogram panels for `none` and each category;
`vs_baseline.png` overlays all scores in each category with all `none` scores
for that generator/model/metric. Histograms do not match or filter images by
base-prompt ID or seed. Both sample sizes are shown; the complete current
dataset has 5,000 scores per category (including `none`) per generator. Here `none` means no modifier; these images
still have their base generation prompt.

Histograms show percentages of images per bin and sum to 100%. They share bin
edges and axis limits within each generator/model/metric. All selected splits
are pooled, and different score aspects/protocols remain separate. The original
three CSV reports are retained; no extra histogram CSVs are created.

In the final notebook cell, `SAVE_DISTRIBUTION_PLOTS` enables export,
`HISTOGRAM_BINS` sets the number of intervals (default 30), and
`PLOT_PREVIEW_LIMIT` controls inline previews (default 2; 0 saves without previews).
To plot existing results without running models, execute the path configuration
cell and then the final cell with `REBUILD_REPORTS_ONLY = True`. An existing
kernel without Matplotlib can install it using `%pip install "matplotlib==3.9.2"`.

LAION also exports paired delta histograms by default (`SAVE_DELTA_PLOTS = True`).
Each modifier image is matched to `none` on generator, model, `base_prompt_id`,
and seed; delta is modifier score minus baseline score. The x axis is delta,
and the y axis is pairs per bin (%). Positive values mean a higher aesthetic
score. Each category has a PNG (300 dpi) and PDF under
`plots/generator=.../model=.../metric=aesthetic_score/deltas/`, with shared bin
edges and axes within each model. Figures mark zero and the mean, and show mean,
median and positive-delta fraction computed from the same pairs as
`mean_deltas.csv`. The distribution requires `per_image_scores.csv`, rather
than just the summary table. Rebuild all LAION plots without inference:

```bash
.venv/bin/python evaluation/rebuild_laion_aesthetic_plots.py
```


### Paired score scatter plots (all evaluation methods)

All five `rebuild_*_plots.py` scripts export one scatter per existing delta
histogram, in a sibling `scatter/` directory with the same modifier filename.
Each point is one matched image pair: X is the score without a modifier, Y is
the score with that modifier. The dashed `y = x` line marks no change; points
above it have positive deltas. Figures show Mean Δ, Median Δ and Positive Δ.
Axes have identical limits and equal scale, with common limits across modifiers
within each generator/model/metric and prompt mode. FG-IAA shares limits across
loaded solo/pairwise modes too. All pairs are plotted with translucent points;
points are rasterized in PDFs to keep files compact.

To add only scatters without rebuilding existing distributions:

```bash
.venv/bin/python evaluation/rebuild_laion_aesthetic_plots.py --scatter-only
.venv/bin/python evaluation/rebuild_clip_correspondence_plots.py --scatter-only
.venv/bin/python evaluation/rebuild_hpsv3_plots.py --scatter-only
.venv/bin/python evaluation/rebuild_fg_iaa_plots.py --mode both --scatter-only
.venv/bin/python evaluation/rebuild_m3_agiqa_plots.py --scatter-only
```

Omit `--scatter-only` to export histograms and scatters together. `--dpi`
(default 300) controls PNG resolution; each figure is also saved as PDF.
The scripts read `per_image_scores.csv`, and FG-IAA pairwise reads
`pairwise/per_pair_scores.csv`. Pairs match generator, model, base prompt ID and
seed, using `modifier_name=none` as baseline. FG-IAA pairwise uses the saved
pair-conditioned baseline score. CLIP full-prompt baseline reuses its base-prompt
similarity where the full value is absent, since the texts coincide.
No inference or source image loading is required, and input CSVs remain unchanged.

With the current saved data this adds 234 figures (468 PNG/PDF files), each with
5,000 pairs: LAION 18, CLIP 36, HPS v3 36, FG-IAA 36, and M3-AGIQA 108.
Existing method, run, prompt-mode, model and metric directory structure is retained.
