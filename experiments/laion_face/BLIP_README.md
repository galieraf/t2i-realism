**BLIP recaptioning of the frozen LAION-Face photographs**

Run commands from the repository root. Each stage is independent: these scripts
do not automatically submit generation or evaluation jobs. The original
`data/laion_face_keep1k_v1` selection, photographs and generated images stay available.
Captioning selects its own Python executable and shares the standard Hugging Face cache.

The new experiment uses exactly the same selected IDs, six frozen modifiers,
512×512 generation settings and `seed = base_prompt_id + 1000`. It creates
1,000 BLIP captions, 7,000 prompts and 21,000 images across the three generators.
BLIP receives the full real photograph without a text prefix or face crop.

1. **Create the captioning environment once.**

   The official BLIP checkpoint uses `.bin` weights. The project's PyTorch 2.5.1
   cannot load those through the current Transformers loader. Install the
   captioning dependencies separately; generation and evaluation use the existing
   `.venv`. Jobs never install packages.

   ```bash
   source scripts/load_env.sh --module-only
   python -m venv .venv-blip
   .venv-blip/bin/python -m pip install -r experiments/laion_face/requirements-blip.txt
   mkdir -p logs
   ```

   `LAION_BLIP_PYTHON` can select another compatible captioning Python executable.
   The first run downloads the processor/tokenizer and PyTorch weights, resolves
   `--revision main` to an immutable commit, and stores all file hashes. Resume
   always uses that same commit. `--revision FULL_COMMIT_SHA` pins it explicitly;
   `--offline` requires the complete snapshot in the Hugging Face cache.

2. **Validate and caption the selected real photographs.**

   ```bash
   source scripts/load_env.sh
   .venv-blip/bin/python experiments/laion_face/caption_laion_face_blip.py --dry-run
   sbatch jobs/laion_face/caption_blip.sbatch --max-images 10
   ```

   Both commands use `.venv-blip`: the batch script explicitly selects its
   Python executable, regardless of the environment activated in your shell.
   The dry-run validates the selected files/IDs/hashes without importing BLIP
   or checking model/CUDA compatibility; the GPU pilot checks actual inference.

   When the pilot has finished, inspect
   `data/captions/laion_face_keep1k_blip_base_v1/caption_audit.csv`, then resume:

   ```bash
   sbatch jobs/laion_face/caption_blip.sbatch
   ```

   Default decoding is deterministic beam search (`do_sample=False`, three
   beams, at most 50 new tokens), with `repetition_penalty=1.2` and
   `no_repeat_ngram_size=3` to discourage token loops. These settings apply to
   every photo and are stored in `run_config.json`. Override them with
   `--repetition-penalty` and `--no-repeat-ngram-size`; values 1.0 and 0 disable
   the respective constraints. Audit captions after inference: the constraints
   do not guarantee a correct description or natural termination.
   Dtype is FP32 and batch size is 8. Changing
   decoding, batch size, device, dtype, input hashes or package/implementation
   versions requires another `--output-dir`. The pilot limit is excluded from
   the frozen configuration. One caption is retained for every selected photo;
   repeated texts are audited, and failed/empty captions stop the job.

   `captions.jsonl` is saved atomically after each batch. `status.json` records
   total/completed counts and completion hashes; `run_error.json` retains the
   most recent error. An interrupted batch is retried on resume. No original
   caption is used as a fallback. `--dry-run` loads no model weights, downloads
   nothing and writes no outputs.

3. **Freeze the derived captions and prompts.**

   ```bash
   .venv/bin/python experiments/laion_face/prepare_laion_face_blip_experiment.py --dry-run
   .venv/bin/python experiments/laion_face/prepare_laion_face_blip_experiment.py
   ```

   Output: `data/laion_face_keep1k_blip_base_v1/`. In `metadata.csv`, `caption`
   now contains the BLIP description, `original_caption` keeps the original
   LAION text verbatim, and `caption_source` is `blip`. Original IDs, order,
   image hashes, paths, modifier texts and review snapshot are preserved.
   `captioning/` contains a frozen copy of captions, config and parent selection
   metadata; `selection.json` commits their provenance and hashes.

   Preparation requires every caption and a completed captioning manifest.
   It never reselects photographs from the current gallery decisions. A new
   snapshot is validated by the existing loader and is compatible with the
   existing generators and evaluators. Preparation also supports
   `--source-experiment`, `--captions-dir`, and `--output-dir`.

4. **Generate the new images.**

   First validate all three engines without weights or output writes:

   ```bash
   .venv/bin/python experiments/laion_face/generate_laion_face.py --generator SD1.4 --experiment-dir data/laion_face_keep1k_blip_base_v1 --disable-safety-checker --output-dir data/generated/laion_face_keep1k_blip_base_v1/512/SD1.4 --dry-run
   .venv/bin/python experiments/laion_face/generate_laion_face.py --generator SD3.5 --experiment-dir data/laion_face_keep1k_blip_base_v1 --dry-run
   .venv/bin/python experiments/laion_face/generate_laion_face.py --generator FLUX.2_klein_9B --experiment-dir data/laion_face_keep1k_blip_base_v1 --dry-run
   ```

   Submit pilots of ten complete groups (70 images per generator):

   ```bash
   sbatch jobs/laion_face/generate_sd14.sbatch --experiment-dir data/laion_face_keep1k_blip_base_v1 --disable-safety-checker --output-dir data/generated/laion_face_keep1k_blip_base_v1/512/SD1.4 --max-base-prompts 10
   sbatch jobs/laion_face/generate_sd35.sbatch --experiment-dir data/laion_face_keep1k_blip_base_v1 --max-base-prompts 10
   sbatch jobs/laion_face/generate_flux2.sbatch --experiment-dir data/laion_face_keep1k_blip_base_v1 --max-base-prompts 10
   ```

   After those jobs finish, repeat each command without `--max-base-prompts 10`
   to complete 7,000 images per generator. SD1.4's explicit output name keeps
   all three model directories consistent. Its disabled checker matches the
   actual saved original `SD1.4/run_config.json`; the generator's default would
   enable it. SD3.5 and FLUX retain their existing A100 job requirements.
   Existing generation locks, resume, token audits and sampling settings apply.

5. **Calculate FID/KID and VGG16 k-NN precision/recall after full generation.**

   ```bash
   sbatch jobs/laion_face/evaluate_blip.sbatch fid SD1.4
   sbatch jobs/laion_face/evaluate_blip.sbatch fid SD3.5
   sbatch jobs/laion_face/evaluate_blip.sbatch fid FLUX.2_klein_9B
   sbatch jobs/laion_face/evaluate_blip.sbatch precision-recall --k 3 5 10
   ```

   Results go to `outputs/laion_face_keep1k_blip_base_v1/512/`, with FID/KID
   under each model and k-NN results under `precision_recall/`. The wrapper
   explicitly selects the BLIP reference/input/output paths. It accepts the
   evaluator's usual extra arguments, including `--dry-run`, `--device cpu` and
   `--cache-dir`. Use the same k values as in the original results when comparing.

   The feature protocols and metric implementations are unchanged. FID/KID
   checks complete coverage before filtering whole blocked groups; k-NN uses
   its default missing-policy error and retains recorded safety statuses.
   A missing image must be generated before primary evaluation. If FID filtering
   changes the selected ID set, the comparison script rejects a direct full-set
   comparison. See the main README for the existing filtering protocols.

6. **Calculate exactly two CLIP distances, then plot them.**

   ```bash
   sbatch jobs/laion_face/evaluate_blip.sbatch clip
   ```

   For each new image G, reference photograph R, and its BLIP caption C:

   ```text
   X = 1 − cosine(CLIP_image(G), CLIP_image(R))
   Y = 1 − cosine(CLIP_image(G), CLIP_text(C))
   ```

   C is the BLIP description of the real photo, **without the modifier**.
   Each row is matched by the same `base_prompt_id` and `sample_id`. There are
   21,000 rows, not an all-pairs matrix or a crossed-caption experiment.
   All selected pairs are retained, with safety/truncation statuses recorded.

   Distances are in `clip_distances/per_image_distances.csv`, with columns
   `distance_generated_real_image`, `distance_generated_caption`, and
   `caption_source=blip`. Normalized embeddings are saved in `embeddings/`,
   including `real_images.npz`, `blip_captions.npz`, and generated archives.
   Embeddings and caption token IDs retain their row identities. CLIP's
   77-token caption audit and cache resume continue to apply.

   Build plots separately, without inference:

   ```bash
   MPLCONFIGDIR=/tmp/t2i-blip-plots .venv/bin/python experiments/laion_face/plot_laion_face_clip_distances.py \
     --input-csv outputs/laion_face_keep1k_blip_base_v1/512/clip_distances/per_image_distances.csv \
     --output-dir outputs/laion_face_keep1k_blip_base_v1/512/clip_distances/plots
   ```

   This produces 21 PNG/PDF scatter plots, a combined PDF, `summary.csv` and
   `plot_index.csv`. Y is correctly labelled as the BLIP caption of the real
   photo. Legacy distance CSVs with `distance_generated_original_caption`
   remain supported and labelled as LAION text. The new evaluator also derives
   its default generated/result paths from `--reference-dir`.

7. **Compare the saved collection metrics with the original experiment.**

   ```bash
   .venv/bin/python experiments/laion_face/compare_laion_face_caption_experiments.py --dry-run
   MPLCONFIGDIR=/tmp/t2i-blip-plots .venv/bin/python experiments/laion_face/compare_laion_face_caption_experiments.py
   ```

   Output: `outputs/laion_face_keep1k_blip_base_v1/comparison/`. The script
   verifies the parent photograph selection, current run manifests, generation
   settings, metric protocols, retained FID IDs and matching k values. It saves
   FID, KID, precision and recall for both branches, `BLIP − LAION` changes,
   modifier-minus-baseline effects, and their difference between branches,
   plus PNG/PDF comparison plots. `--no-plots` writes tables/config only.

   The original and new text distances refer to different captions. This tool
   therefore compares collection metrics; the requested new CLIP scatter plots
   are produced independently in stage 6. No distance to the old LAION text is
   added to the new CLIP evaluation.

CPU contract tests use synthetic photos, a mock captioner/generator and synthetic
CLIP embeddings, without downloading any weights:

```bash
MPLCONFIGDIR=/tmp/t2i-blip-tests .venv/bin/python -m unittest discover -s tests -p 'test_laion_face_blip.py'
```

**Compare real-to-generated CLIP image distances across caption branches**

After both branches have saved their CLIP distances, run:

```bash
.venv/bin/python experiments/laion_face/plot_laion_vs_blip_image_distances.py --dry-run
MPLCONFIGDIR=/tmp/t2i-laion-blip-plots .venv/bin/python \
  experiments/laion_face/plot_laion_vs_blip_image_distances.py
```

This uses the existing `per_image_distances.csv`, `run_config.json`, and
`embeddings/real_images.npz` in the original and BLIP `512/clip_distances/`
directories. The saved generation configuration files are checked for matching
sampling settings. No CLIP/BLIP model is imported, no weights are loaded, and
no images or text are re-encoded. Both axes use **image-to-image** distances:

```text
X = cosine distance(real photo, generated image from original LAION caption)
Y = cosine distance(the same real photo, generated image from BLIP caption)
```

Rows are joined by generator, model, category, `base_prompt_id`, `sample_id`,
`prompt_id`, and seed, regardless of table/archive row order. The script rejects
incomplete groups, different real-photo embeddings, different CLIP inference
protocols, and changed or mismatched generation settings. Evaluator source hashes
may differ because caption-source support was added between the saved runs;
the feature-extraction protocol and real-image features must still agree.

Default output: `reports/clip_laion_vs_blip/`. There are 21 standalone PNG/PDF
scatter plots (1,000 points each), one `all_scatter_plots.pdf`,
`paired_distances.csv`, `summary.csv`, `plot_index.csv`, and an input-hash manifest.
Use `--laion-dir`, `--blip-dir`, and `--output-dir` for other saved result paths.

All plots use the same limits on both axes. Below the diagonal `y=x`, the BLIP
generation is closer to the real photo; above it, the LAION generation is closer.
Only the equal-distance diagonal is drawn; the regression line is omitted.
The presentation matches the paired scatter plots in `outputs/image_scores`:
blue points with moderate transparency, square axes, a readable model/category title,
an upper-left diagonal legend, and upper-right statistics. Plot annotations show
only `Mean Δ`, `Median Δ`, and `BLIP closer`. Both delta statistics are computed
from the paired differences `BLIP distance − LAION distance`; a negative median
means the BLIP generation is closer in a typical pair, while a positive median
means it is farther away. The median is less sensitive to extreme differences
than the mean. The mean label explicitly states `BLIP − LAION` to make the sign
convention visible. Sample counts and correlations are omitted
from the figures.
The summary retains counts, Pearson r, Spearman rho, R², mean/median
`BLIP − LAION` distance, and the proportions of
BLIP-closer, LAION-closer and tied pairs (absolute tie tolerance 1e-7).
All samples remain included; any blocked/legacy-black image in either branch is
marked separately. Correlation describes association between the two distances;
the diagonal and signed differences indicate which branch is closer. CLIP image
distance measures embedding similarity, rather than photorealism directly.

Synthetic saved-feature tests:

```bash
MPLCONFIGDIR=/tmp/t2i-laion-blip-tests .venv/bin/python -m unittest discover \
  -s tests -p 'test_laion_vs_blip_image_distances.py'
```
