## Cluster environment and model caches

From the repository root, load the Python module and activate the main environment:

```bash
source scripts/load_env.sh
python --version
```

Use this shell for generation, training, local checks and reports. The Slurm
launchers load their own environment. HPSv3, FG-IAA and M3-AGIQA inference use
their dedicated launchers described below. To load the cluster Python module
before creating a virtual environment, use `source scripts/load_env.sh --module-only`.

Generation, BLIP, HPSv3, FG-IAA and M3-AGIQA use the standard Hugging Face Hub
cache at `$HOME/.cache/huggingface/hub`. To use another shared location, set
`HF_HUB_CACHE` before starting Python, Slurm or Jupyter. Run with `--offline`
after the required weights are available there. For gated models, authenticate
with `hf auth login` or set `HF_TOKEN_PATH` to an existing token file.

`models/evaluation_cache` holds project assets such as OpenAI CLIP checkpoints,
the LAION Aesthetic head and evaluator source checkouts. The evaluators'
`--cache-dir` option controls those project assets.

## LAION-Face

To repeat the selected-photo experiment with BLIP-generated descriptions, see
the [BLIP workflow](scripts/laion_face/BLIP_README.md), including independent
captioning/generation jobs, metric calculations, and the two paired CLIP distances.

All LAION-Face scripts, gallery assets, Slurm jobs, and additional dependencies
are in `scripts/laion_face/`. The [single guide](scripts/laion_face/README.md)
covers downloading, manual review, freezing the first 1,000 `keep` records,
generating 7,000 images per model at 512x512, and running FID/KID separately.
Install its dependencies from `scripts/laion_face/requirements.txt`.
The guide also covers [paired CLIP distances](scripts/laion_face/README.md#paired-clip-distances-calculate-first-plot-later):
first save embeddings and generated-to-real-photo/caption distances, then build
one scatter plot per generator/category from the saved CSV.
For collection-level evaluation of each model/modifier against the same 1,000
real photos, see [VGG-16 k-NN precision/recall](scripts/laion_face/README.md#vgg-16-knn-precision-and-recall).
This evaluator uses existing images, saves baseline deltas and paired stability
subsamples, and runs independently of generation, FID and CLIP.

## Thesis score tables

```bash
MPLCONFIGDIR=/tmp/t2i-report-matplotlib .venv/bin/python scripts/build_score_summary.py
```

`reports/score_summary/` contains PDF, Markdown and CSV tables with baseline
means, modifier means and matched mean deltas for every generator and evaluator.
Base/full, FG-IAA solo/pairwise and the three M3 aspects remain separate.
`effects_for_graphs.md` identifies the largest positive and largest absolute
mean changes within each generator/metric/protocol, with links to saved plots.
The script uses saved scores and summaries without running inference.

Collect the original PDFs for the selected largest positive and absolute effects:

```bash
.venv/bin/python scripts/collect_selected_effect_graphs.py
```

The PDFs, English index and source manifest are saved alongside the tables in
`reports/selected_effect_graphs/`, with a downloadable archive at
`reports/selected_effect_graphs.zip`. Plots selected by both criteria are stored once.

Use `--compact` to collect only the largest absolute mean effect for each
generator and metric: Full for CLIP, HPSv3 and M3; Pairwise for FG-IAA; image-only
for LAION. The 21 PDFs have numbered filenames identifying method, protocol,
generator, modifier and direction, and are saved in
`reports/selected_effect_graphs_compact/` with a separate ZIP archive.

Use `--main-text` for five illustrative graphs, one per evaluation method,
selecting the largest absolute mean change across generators and modifiers.
M3 uses Authenticity / Full because it assesses perceived realism. Outputs are
in `reports/main_text_graphs/` and `reports/main_text_graphs.zip`.

For six examples from FLUX only (two positive and two negative image-score
graphs, plus CLIP and M3 prompt correspondence), run
`.venv/bin/python scripts/build_flux_thesis_examples.py`.
`reports/flux_thesis_examples/` contains the original graph PDFs and the existing
random matched image matrices for the three selected modifiers, with an English
index and source manifests. A ZIP is saved alongside the folder.

## Thesis image-pair matrices

Build 18 gapless image matrices (three generators × six modifier categories),
each containing four randomly sampled matched baseline/modified pairs:

```bash
MPLCONFIGDIR=/tmp/t2i-report-matplotlib .venv/bin/python scripts/build_image_pair_matrices.py --seed 20261018
```

Outputs are in `reports/image_pair_matrices/`: separate lossless PNGs and PDFs,
a combined PDF, source/selection manifest, and `image_pair_matrices.zip`.
Each matrix has four rows of one pair; baseline is always left of its modified
counterpart. There are no gaps, borders, or embedded labels. At 12 cm wide,
the square-image matrix is 24 cm high. Sampling uses four distinct scenes and
matched generation seeds, without filtering on quality scores.

To build ten matrices per generator/category (180 total) in a separate folder:

```bash
MPLCONFIGDIR=/tmp/t2i-report-matplotlib .venv/bin/python scripts/build_image_pair_matrices.py --seed 20261018 --matrices-per-category 10 --output-dir reports/image_pair_matrices_10
```

The expanded set uses 40 distinct scenes in each generator/category, with no
repeated scenes across its ten matrices. The first matrix preserves the earlier
sample. Individual PNGs and PDFs are grouped by generator and category;
`INDEX.csv` maps all matrices to pages in the combined PDF. Notes are in English.

## Supervisor review package

Build an English PDF atlas from the original CLIP, FG-IAA, LAION, HPSv3, and M3-AGIQA
distribution and delta PDF plots, plus a separate classifier result table:

```bash
.venv/bin/python -m pip install -r requirements-report.txt
MPLCONFIGDIR=/tmp/t2i-report-matplotlib .venv/bin/python scripts/build_evaluation_atlas.py --date 2026-10-11
```

The shareable archive is `reports/supervisor_review/evaluation_review_package.zip`.
It contains a 148-page atlas with 699 original vector figures, a graph-reading
guide, short evaluator descriptions, clickable contents,
and bookmarks, plus the classifier table in separate PDF and CSV files.
No inference or plots are rerun; evaluation outputs are preserved. See
[the package notes](reports/supervisor_review/README.md) for scope and usage.

## Prompt-component classifier

`scripts/train_prompt_component_classifier.py` trains a six-output multi-label
ViT-B/16 classifier. It reads `image_path` and `modifier_name` from generated
image metadata, treating `none` as six absent components. The default
preprocessing is resize to 384x384, ImageNet normalization, and random
horizontal flipping.

Run one experiment per image-generation model, using a separate output
directory for each run:

```bash
.venv/bin/python scripts/train_prompt_component_classifier.py \
	--metadata data/generated/FLUX.2_klein_9B_prompt_v2/metadata.csv \
	--image-root data/generated/FLUX.2_klein_9B_prompt_v2 \
	--output-dir outputs/flux2_klein_prompt_components

.venv/bin/python scripts/train_prompt_component_classifier.py \
	--metadata data/generated/SD1.4_prompt_v2/metadata.csv \
	--image-root data/generated/SD1.4_prompt_v2 \
	--output-dir outputs/sd14_prompt_components

.venv/bin/python scripts/train_prompt_component_classifier.py \
	--metadata data/generated/SD3.5_prompt_v2/metadata.csv \
	--image-root data/generated/SD3.5_prompt_v2 \
	--output-dir outputs/sd35_prompt_components
```

Use `--dry-run` first to validate metadata and image paths without loading
pretrained weights. Use `--no-horizontal-flip` when left/right orientation is
semantically important. Each run stores `best_model.pt`, `config.json`, and
`history.csv` with aggregate train/validation metrics for every epoch.
The best checkpoint (selected by validation macro-F1) is evaluated on validation
and test data, producing `val_metrics.json`, `test_metrics.json`,
`val_per_label_metrics.csv`, `test_per_label_metrics.csv`, and
`val_confusion_matrices.png` / `test_confusion_matrices.png`.
Use a new output directory for each retraining run; reusing one overwrites
the checkpoint, history, and reports.
Both classifiers default to at most 50 epochs (`--epochs`), with early stopping
after 5 consecutive epochs without improvement in validation F1
(`--early-stopping-patience`). Final reports use the best checkpoint.

Reported metrics:

- F1 per component and macro/micro F1, plus precision and recall.
- Accuracy per component; `hamming_accuracy` is the fraction of correct binary
  decisions, while `exact_match_accuracy` requires all components of an image
  to be correct.
- Balanced accuracy per component, `(sensitivity + specificity) / 2`, and
  its unweighted component mean, `macro_balanced_accuracy`.
- AU-ROC and equal-error rate (EER) per component, with macro (unweighted
  component mean) and micro (all image/component pairs pooled) aggregates.
  Both use probabilities before thresholding. EER is the intersection of
  FPR and FNR using linear interpolation along the empirical ROC, with tied
  scores grouped together; lower is better. It does not change the decision
  threshold used for F1, accuracy, or confusion matrices (`--threshold`, default
  0.5).
- One 2x2 confusion matrix per component in JSON and PNG, with true labels on
  rows and predicted labels on columns: `[[TN, FP], [FN, TP]]`. Scalar counts
  and positive/negative support are also included in the per-component CSV.

If a component has only one target class in a split, its AU-ROC, EER, and
balanced accuracy are recorded as JSON `null` (empty CSV cells) and excluded
from their macro averages. `valid_binary_labels` records how many components
contributed; if none do, those macro averages are also `null`. Undefined
precision, recall, and F1 use zero. Training metrics accumulate predictions
made during parameter updates; validation/test metrics evaluate fixed weights.

Run the metric and reporting checks without a GPU or pretrained weights:

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_prompt_component_classifier.py'
```

Submit a GPU training job through Slurm by passing the classifier arguments
after the batch script. Add `--smoke-test` to run one tiny epoch and verify
weight loading, forward/backward training, checkpointing, and metric output:

```bash
sbatch scripts/train_prompt_component_classifier.sbatch \
	--metadata data/generated/SD3.5_prompt_v2/metadata.csv \
	--image-root data/generated/SD3.5_prompt_v2 \
	--output-dir outputs/sd35_prompt_components_smoke \
	--smoke-test
```

The current v2 datasets contain either no modifier or one modifier per prompt,
so this model measures component presence but cannot learn interactions between
multiple simultaneous components until combination prompts are generated.

## Binary classifier for one component

`scripts/train_binary_prompt_component_classifier.py` trains a separate
ViT-B/16 with one output: `0` = no modifier, `1` = only the chosen component.
Select the component with `--component` (one of the names in
`data/prompts/prompt_components_v2.json`). For example:

```bash
.venv/bin/python scripts/train_binary_prompt_component_classifier.py \
  --component lighting \
  --metadata data/generated/SD3.5_prompt_v2/metadata.csv \
  --image-root data/generated/SD3.5_prompt_v2 \
  --output-dir outputs/sd35_binary_lighting \
  --dry-run
```

Remove `--dry-run` to train locally, or submit a GPU job:

```bash
sbatch scripts/train_binary_prompt_component_classifier.sbatch \
  --component lighting \
  --metadata data/generated/SD3.5_prompt_v2/metadata.csv \
  --image-root data/generated/SD3.5_prompt_v2 \
  --output-dir outputs/sd35_binary_lighting
```

Use a separate output directory for each component, generator, and retraining
run. Other training options are shared with the multi-label script.

The script reads the existing metadata; no separate dataset preparation is
needed. It requires `base_prompt_id` and either `modifier_name` or the full
set of component `label_*` columns. Images with other components, including
combinations containing the selected component, are excluded. Existing splits
are preserved and checked for base-prompt leakage. If all split values are
absent, the full metadata is grouped and split before selecting the two classes.
Partially specified or unknown split values are rejected.

Every retained base prompt must have a baseline/selected-component pair with
matching `seed` and `model` when those fields are supplied. Missing or duplicate
members of a pair produce an error, rather than silently changing the class
balance. Only image paths used by the run are checked. `--dry-run` prints class
counts and validates paths without loading weights. `--smoke-test` selects up
to two complete pairs per split. `--max-train-images`, `--max-val-images`, and
`--max-test-images` also select whole pairs (odd limits round down; minimum 2).

The model uses BCE loss and a probability threshold of 0.5 by default. The best
checkpoint is selected by **validation F1 for the positive class**. Reports and
history include `f1`, `auroc`, `accuracy`, `balanced_accuracy`, and `eer`, plus
the shared aggregate fields. With one output, `macro_f1`/`micro_f1` equal the
positive-class F1; they are not an average of F1 for classes 0 and 1. Balanced
accuracy equals accuracy because both classes have equal support. Metrics use
all batches of a split together; AU-ROC and EER use unthresholded probabilities.
Validation/test confusion matrices use `[[TN, FP], [FN, TP]]` and are saved in
JSON and PNG. Checkpoint and report filenames match the multi-label script.

`selected_metadata.csv` records exactly which images, labels, and splits were
used. `config.json` records the selected component and class counts per split.

Run both classifier test suites without downloading weights:

```bash
.venv/bin/python -m unittest discover -s tests -p 'test*prompt_component_classifier.py'
```

## M3-AGIQA image scoring

### Python and Slurm jobs (without Jupyter)

`src/evaluate_m3_agiqa.py` runs the notebook pipeline from the command line.
Submit these commands **from the project root** to queue three independent jobs:

```bash
mkdir -p logs
sbatch --job-name=m3_quality scripts/evaluate_m3_agiqa.sbatch --aspect quality
sbatch --job-name=m3_correspondence scripts/evaluate_m3_agiqa.sbatch --aspect correspondence
sbatch --job-name=m3_authenticity scripts/evaluate_m3_agiqa.sbatch --aspect authenticity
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
sbatch scripts/evaluate_m3_agiqa.sbatch --aspect quality \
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
sbatch scripts/evaluate_m3_agiqa.sbatch --aspect quality --prompt-modes base_prompt
```

Each results directory saves standalone category histograms and baseline overlays
in PNG (300 dpi) and PDF under `plots/full_prompt/` or `plots/base_prompt/`.
These folders contain generator/model/metric folders with `by_category/` and
`vs_baseline/`. Titles omit technical dataset names and sample counts.
Rebuild all existing M3 plots from saved CSVs using the main environment:

```bash
.venv/bin/python src/rebuild_m3_agiqa_plots.py
```

To select one run, add `--output-dir outputs/image_scores/m3_agiqa_jobs/full_prompts/quality`.

Within an existing GPU allocation, run directly using the same environment:

```bash
bash scripts/m3_agiqa_kernel.sh --python src/evaluate_m3_agiqa.py --aspect quality
```

These operations need no GPU and do not download or load models:

```bash
.conda-m3-agiqa/bin/python src/evaluate_m3_agiqa.py --help
.conda-m3-agiqa/bin/python src/evaluate_m3_agiqa.py --aspect quality --dry-run --max-base-prompts 2
.conda-m3-agiqa/bin/python src/evaluate_m3_agiqa.py --aspect quality --rebuild-reports-only
```

`--no-plots` disables PNG export; `--histogram-bins` defaults to 30.
Rebuilding reads the selected output directory's existing `per_image_scores.csv`.

M3 exports paired delta histograms for quality, correspondence and authenticity,
for each explicitly selected prompt mode. Files live under
`plots/full_prompt/` or `plots/base_prompt/`, in the corresponding metric's
`deltas/` folder. A small `Full prompt` or `Base prompt` badge appears in the lower-right
corner; titles contain only model/category labels. The layout matches LAION and HPSv3: zero and mean lines,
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

`src/evaluate_m3_agiqa.ipynb` scores all generators and modifier categories using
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

`src/m3_agiqa_utils.py` adapts pinned upstream source in memory: it excludes
unused training imports, loads one model per aspect, validates predictor heads,
and propagates errors instead of recording failed predictions as zero.
Per-image progress is saved to technical JSON logs under `.cache/`; only three
combined result CSVs are exported after the selected passes finish.
The notebook also supports rebuilding reports from saved scores without inference.

## HPSv3 without Jupyter

`src/evaluate_hpsv3.py` runs the same full-prompt and base-prompt scoring as
`src/evaluate_hpsv3.ipynb`. Both columns are saved in
`outputs/image_scores/hps_v3/per_image_scores.csv`; summary tables and plots
include both protocols. Existing full-prompt batches are reused, and the new
base-prompt pass resumes from `hps_v3/base_prompt_cache/`. Identical baseline
prompts reuse the full-prompt score. Do not run the notebook and CLI concurrently
against the same output directory.

The prepared Slurm script requests one A100 in `amdgpulong`, 4 CPUs, 48 GB RAM,
and two hours. Submit manually from the project root:

```bash
mkdir -p logs
sbatch scripts/evaluate_hpsv3.sbatch
```

The job uses the existing `.venv-hpsv3-py312` via `scripts/kernel_hpsv3.sh`;
it does not install dependencies. A time-limited run can be submitted again
to resume completed scoring batches. Two hours is a job limit, not an estimate
that the entire dataset will finish in that time.

CPU-only validation and report rebuilding (no model downloads):

```bash
.venv/bin/python src/evaluate_hpsv3.py --help
.venv/bin/python src/evaluate_hpsv3.py --dry-run --max-base-prompts 2
.venv/bin/python src/evaluate_hpsv3.py --rebuild-reports-only
```

For a small GPU trial, pass `--max-base-prompts 2` to the sbatch script.
For an existing GPU allocation, run
`bash scripts/kernel_hpsv3.sh --python src/evaluate_hpsv3.py`.
Options include `--generators`, `--splits`, `--batch-size`, `--output-dir`,
`--offline`, and `--no-plots`. Rebuilding requires both full-prompt
and base-prompt scores in the saved CSV; run scoring to completion first.

HPSv3 also exports paired delta distributions by modifier, with the same layout
as LAION (Mean Δ, Median Δ, Positive Δ). Full and base modes have separate
folders under `plots/full_prompt/` and `plots/base_prompt/`, including the score
distributions and `deltas/` figures. Each figure has a small `Full prompt` or `Base prompt` badge in the lower-right corner. Full deltas compare each image against its own generation
prompt; base deltas hold the scene description fixed for the paired images.
The rebuild script requires both score columns in `per_image_scores.csv`
and always builds both modes; missing columns cause an error. Old plots outside
these prompt-mode folders are left in place. To rebuild manually without models:

```bash
.venv/bin/python src/rebuild_hpsv3_plots.py
```

## FG-IAA without Jupyter

`src/evaluate_fg_iaa.py` runs the same solo and pairwise calculations as
`src/evaluate_fg_iaa.ipynb`, without reading the notebook at runtime. The default
`--mode both` scores images independently, then compares every modifier with its
matching baseline once in the order `(modified, baseline)`. Pair preprocessing uses
`src/fg_iaa_pairwise.py`; positive delta means the modifier has a higher aesthetic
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
sbatch scripts/evaluate_fg_iaa.sbatch --max-base-prompts 2
# Full dataset, both protocols:
sbatch scripts/evaluate_fg_iaa.sbatch
# Only the new pairwise calculation:
sbatch scripts/evaluate_fg_iaa.sbatch --mode pairwise
```

The script requests one A100 in `amdgpulong`, 4 CPUs, 48 GB RAM, and 24 hours,
following this repository's cluster configuration. The time limit is not a runtime
estimate; resubmit the same command to resume completed batches. Override resources
with `sbatch` options before the script path. Create `logs/` before submission.
The launcher loads `Python/3.12.3-GCCcore-13.3.0`; it does not install packages.
For an existing GPU allocation:

```bash
bash scripts/kernel_fg_iaa.sh --python src/evaluate_fg_iaa.py --mode pairwise
```

CPU checks and report rebuilding require pandas/tqdm, but no model or GPU:

```bash
.venv/bin/python src/evaluate_fg_iaa.py --help
.venv/bin/python src/evaluate_fg_iaa.py --dry-run --max-base-prompts 2
.venv/bin/python src/evaluate_fg_iaa.py --rebuild-reports-only
.venv/bin/python src/evaluate_fg_iaa.py --mode pairwise --rebuild-reports-only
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
.venv/bin/python src/rebuild_fg_iaa_plots.py --mode both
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
.venv/bin/python src/rebuild_clip_correspondence_plots.py
```

PNG (300 dpi) and PDF figures are separated into
`outputs/image_scores/clip_correspondence/plots/full_prompt/` and `base_prompt/`.
Each generator/model/metric folder contains `by_category/`, `vs_baseline/`,
and `deltas/`. A small `Full prompt` or `Base prompt` badge appears in the lower-right corner.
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
`save_distribution_plots` from `src/image_scoring_utils.py`. For each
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
.venv/bin/python src/rebuild_laion_aesthetic_plots.py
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
.venv/bin/python src/rebuild_laion_aesthetic_plots.py --scatter-only
.venv/bin/python src/rebuild_clip_correspondence_plots.py --scatter-only
.venv/bin/python src/rebuild_hpsv3_plots.py --scatter-only
.venv/bin/python src/rebuild_fg_iaa_plots.py --mode both --scatter-only
.venv/bin/python src/rebuild_m3_agiqa_plots.py --scatter-only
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
