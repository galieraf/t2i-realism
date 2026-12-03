# CLIP prompt correspondence

Run from the project root in the existing `.venv` (OpenAI `clip`, PyTorch,
torchvision, pandas, Pillow, tqdm and matplotlib). No separate environment is
needed. LAION aesthetic uses ViT-L/14 and FG-IAA uses ViT-B/16; their weights
cannot replace the OpenAI ViT-B/32 checkpoint used here.

```bash
source scripts/load_env.sh

# Validate all metadata, image paths and CLIP token lengths without loading weights.
python evaluation/evaluate_clip_correspondence.py --dry-run

# Score all three generated datasets and produce the reports.
python evaluation/evaluate_clip_correspondence.py
```

The first scoring run downloads missing ViT-B/32 weights to
`models/evaluation_cache/clip/ViT-B-32.pt`. An existing checkpoint in the default
`~/.cache/clip` is also reused. `--offline` requires valid cached weights.
The device defaults to CUDA when available, otherwise CPU; use `--device cuda`
to require a GPU. For a small first run, use `--max-base-prompts 2 --output-dir
outputs/image_scores/clip_smoke`. `--generators SD3.5_prompt_v2` selects one dataset.

## Outputs

For the revised v3 datasets, compare all images (baseline and modified) only
against their base scene text with `--base-only`:

```bash
sbatch --partition=gpu --time=12:00:00 jobs/evaluation/evaluate_clip_correspondence.sbatch \
  --base-only --offline \
  --generators SD1.4_prompt_v3 SD3.5_prompt_v3 FLUX.2_klein_9B_prompt_v3 \
  --output-dir outputs/image_scores_prompt_v3/clip_correspondence/base_prompt
```

This mode produces only `clip_sim_base` scores and reports, including paired
deltas against the unmodified images. Full prompts are not tokenized or scored.
Without `--base-only`, both text variants are scored as before. Report rebuilding
detects the available score columns from the saved CSV.

The default directory is `outputs/image_scores/clip_correspondence`:

- `per_image_scores.csv`: metadata and raw cosine similarities. `clip_sim_base`
  is populated for every image; `clip_sim_full` only for modifiers. Full scores
  for `none` are empty, not zero.
- `summary.csv`: count, mean and sample standard deviation by generator, model
  and modifier. `full_count` is zero for `none`; standard deviation is empty
  when only one image is available. All splits and seeds are pooled.
- `plots/<generator>/*_clip_sim_base_boxplot.png`: all modifiers and `none`,
  one standalone figure per model.
- `plots/<generator>/*_clip_sim_full_boxplot.png`: modifiers only, one figure per
  model. Figures use readable model names and a common vertical scale within
  each metric. Both 300 dpi PNG and vector PDF versions are saved.
- `run_config.json` and two subdirectories with resumable batch caches.

Images are encoded once each; unique required texts are encoded once per run.
Both features are L2-normalized and their dot product is the cosine similarity
(higher is better). Paired reports use the raw cosine scores to compute the
difference between each modified image and its matched baseline.
Texts over CLIP's 77-token context limit cause an explicit error, without
truncation. Standard OpenAI CLIP image preprocessing includes a center crop.

Rerun the same command after interruption to reuse completed batches. Image or
metadata changes invalidate the corresponding cache entries; changes to model,
script or inference configuration require a new output directory. Run only one
process per output directory. Reports can be rebuilt without loading CLIP:

```bash
.venv/bin/python evaluation/evaluate_clip_correspondence.py --rebuild-reports-only
```

This reads `per_image_scores.csv` without loading model weights or rescoring
images. For a nondefault results folder, add `--output-dir <folder>`.
Use `evaluation/rebuild_clip_correspondence_plots.py --output-dir <folder>` to rebuild
distributions, paired deltas and scatter plots for the saved score columns.
Older combined plots in the output root are left untouched; use the separate
figures under `plots/`.

Checks without pretrained weights:

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_clip_correspondence.py'
```

## Slurm and precision

```bash
mkdir -p logs
# gpulong, one GPU: compatible with V100; does not pin a particular GPU type.
sbatch jobs/evaluation/evaluate_clip_correspondence.sbatch

# Alternatively, explicitly request A100 using the project's existing partition.
sbatch --partition=amdgpulong --gres=gpu:a100:1 jobs/evaluation/evaluate_clip_correspondence.sbatch
```

Submit one of these jobs per output directory. The partition/GRES conventions
match existing project scripts; live Slurm availability was not verified.

The script preserves OpenAI CLIP's native precision policy: on CUDA, selected
convolution, linear, attention and projection weights use FP16, while LayerNorm
computes in FP32. On CPU the model is converted to FP32. Embeddings are converted
to FP32 before normalization and cosine computation in either case. Actual
parameter dtypes are printed and recorded in `run_config.json`.

V100 supports the required FP16 Tensor Core operations. A100 also supports them
and adds native BF16 support, but BF16 is not required or selected here. BF16 has
a wider exponent range than FP16 but fewer mantissa bits; it is not inherently
more accurate. Keeping the official inference policy is the default for this
evaluation; no numerical equivalence between precision modes has been measured.

Sources: [OpenAI CLIP model implementation](https://github.com/openai/CLIP/blob/main/clip/model.py),
[loader](https://github.com/openai/CLIP/blob/main/clip/clip.py),
[NVIDIA A100 and V100 comparison](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/).
