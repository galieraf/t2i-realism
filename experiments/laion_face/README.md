# LAION-Face: download, review, generation, and FID/KID

For the derived experiment using BLIP descriptions of the **same selected real
photographs**, see [BLIP recaptioning and evaluation](BLIP_README.md). It covers
captioning, prompt freezing, the existing generators, FID/KID, k-NN precision/recall,
and the two paired distances generated-to-real-photo and generated-to-BLIP-caption.
For a direct image-to-image comparison of the caption branches, run
`plot_laion_vs_blip_image_distances.py` on their saved CLIP results; see the
[BLIP guide](BLIP_README.md). Its X/Y axes compare the same real photo with
generations from LAION/BLIP captions, respectively.

All LAION-Face scripts, gallery assets, Slurm jobs, documentation, and additional
dependencies are collected in this directory. Run commands from the repository
root with the existing `.venv`. Each stage is launched independently.

The current collection has 7,000 downloaded photos. The frozen experiment uses
the first 1,000 of 1,009 manually kept photos. If you already have that selection,
go directly to [generation](#generate-images-separately).

| File | Purpose |
| --- | --- |
| `prepare_laion_face.py` | Recover original LAION metadata, download photos, optionally detect faces |
| `review_laion_face.py` and `gallery/` | Browser gallery and durable manual decisions |
| `prepare_laion_face_experiment.py` | Freeze the first 1,000 keep records and expand their captions |
| `laion_face_experiment.py` | Shared experiment storage and validation |
| `generate_laion_face.py` | Run one of the three existing generation engines |
| `evaluate_laion_face_fid.py` | Validate complete groups and calculate FID/KID |
| `evaluate_laion_face_precision_recall.py` | Evaluate every model/modifier against the fixed reference with VGG-16 k-NN precision/recall |
| `precision_recall_data.py` | Read-only input inventory, correspondence validation and exclusion audit |
| `vgg16_features.py` | Pinned FC2-ReLU features and resumable, unnormalized feature cache |
| `knn_precision_recall.py` | Bounded-memory exact metric and paired stability subsamples |
| `evaluate_laion_face_clip_distances.py` | Save CLIP embeddings and paired image/image and image/caption distances |
| `plot_laion_face_clip_distances.py` | Build scatter plots and regression summaries from the saved distance CSV |
| `clip_distance_utils.py` | Shared embedding cache, paired cosine distances, and regression statistics |
| `safety_tracking.py` | Record pipeline NSFW flags, summarize blocks, and filter complete caption groups |
| `*.sbatch`, `env.sh` | Independent Slurm jobs and their environment setup |
| `requirements.txt` | Combined LAION-Face dependencies |

## Environment

```bash
source scripts/load_env.sh
python -m pip install -r experiments/laion_face/requirements.txt
```

The single requirements file combines metadata, detector, and FID dependencies.
The existing project environment supplies the shared generation libraries,
PyTorch, Pillow, requests, Hugging Face Hub, NumPy, and SciPy. Jobs do not install
packages. InsightFace 0.7.3 builds an extension and needs a C++ compiler, provided
by the project's Python/GCC module.

The local commands below assume this environment is loaded. LAION-Face Slurm
jobs use the same [cache defaults](../../README.md#cluster-environment-and-model-caches).

The detector uses `onnxruntime-gpu==1.20.2` for both CPU and CUDA, matching the
project's PyTorch 2.5.1+cu124 / cuDNN 9 setup. Install only one ONNX Runtime
distribution: if the CPU `onnxruntime` package is already present, uninstall it
before installing this requirements file. Other environments may need different
CUDA/cuDNN-compatible versions. Generation/FID dependency setup needs no GPU;
actual generation and CUDA inference need an allocation.

## Original metadata and image downloading

The source is the official [FacePerceiver LAION-Face repository](https://github.com/FacePerceiver/LAION-Face)
and [ID dataset](https://huggingface.co/datasets/FacePerceiver/laion-face).
`prepare_laion_face.py metadata` downloads `laion_face_ids.pth`, follows the
official original LAION-400M shard mapping, and recovers the original `URL` and
`TEXT`. It streams all 32 metadata shards and prepares a deterministic candidate
pool ordered by `SHA256(seed:SAMPLE_ID)`, with seed 42 and 50,000 candidates by
default. This stage can take much longer than downloading a small image pilot.
It does not download the full image dataset.

```bash
.venv/bin/python experiments/laion_face/prepare_laion_face.py metadata
```

The default dataset is `data/laion_face/`; reusable source material is cached in
`.cache/laion_face/`. Local original metadata can be supplied with
`--parquet /path/to/original_part.parquet --face-ids /path/to/laion_face_ids.pth
--shard 0`. A larger candidate pool uses `--candidates 100000` in a new output
directory. Reusing an existing candidate pool avoids repeating metadata recovery.

The download stage keeps original captions verbatim, applies EXIF orientation
and RGB conversion, and saves lossless PNGs at native dimensions. Both width and
height must be at least 512; `--min-side` can raise this threshold. It rejects
decoder failures, oversized images, and duplicate IDs, URLs, or decoded RGB pixel
hashes. It does not detect near-duplicates or crop/align faces. Available URLs
and manual selection affect which photographs end up in the collection.

For a fresh dataset, start with a small target and then extend it:

```bash
.venv/bin/python experiments/laion_face/prepare_laion_face.py download --count 500
.venv/bin/python experiments/laion_face/prepare_laion_face.py download --count 1000
```

`--count` is the total target number of accepted photos. The current dataset
was extended to 7,000; resume it with its original count and detector settings.
Downloads use eight workers, 10-second timeouts, and a 20 MB response limit by
default. Results are accepted in candidate order. `--max-attempts 3000` limits
attempts for one invocation; an incomplete run exits nonzero and can be resumed.
Failed URLs remain recorded rather than being retried and changing the order.
Previously saved images are checksum-verified on resume.

### Optional SCRFD face detection

Supply `--face-model` to require at least one SCRFD detection after image checks.
The [official SCRFD project](https://github.com/deepinsight/insightface/tree/master/detection/scrfd)
describes models and ONNX export. The project's model is also distributed by
[ByteDance InfiniteYou](https://huggingface.co/ByteDance/InfiniteYou/blob/main/supports/insightface/models/antelopev2/scrfd_10g_bnkps.onnx).

```bash
mkdir -p models/laion_face
curl -fL \
  https://huggingface.co/ByteDance/InfiniteYou/resolve/main/supports/insightface/models/antelopev2/scrfd_10g_bnkps.onnx \
  -o models/laion_face/scrfd_10g_bnkps.onnx

.venv/bin/python experiments/laion_face/prepare_laion_face.py download --count 500 \
  --face-model models/laion_face/scrfd_10g_bnkps.onnx \
  --face-device cpu --face-threshold 0.5
```

The known model SHA256 is
`5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91`.
The downloader records the actual weights hash, package versions, confidence
threshold, NMS, input size, and provider in `selection_config.json`.

For CUDA detection, request an interactive GPU in a `*fast` partition, load the
same Python module, and run with `--face-device cuda`:

```bash
srun --partition=gpufast --gres=gpu:1 --cpus-per-task=4 \
  --mem=16G --time=02:00:00 --pty bash
```

The CLI preloads PyTorch's CUDA/cuDNN libraries and restarts itself once with the
environment's library directories on `LD_LIBRARY_PATH`. It verifies the CUDA
provider and runs a warm-up before any explicit cleanup. Runtime/provider
failures stop the run; an image-processing failure or zero faces rejects only
that candidate. CPU detection is the default. Resume with the same device and
detector settings. To add detection to a collection made without it, start a new
output directory or explicitly reset the old download.

Saved `faces` include pixel and normalized boxes, confidence, area ratio, and
landmarks when available. Coordinates refer to the saved EXIF-oriented full
image. `max_face_area_ratio` is the largest bounding-box area divided by the full
image area. There is no automatic face-size filter; `--face-threshold` controls
detection confidence, not face size. Input size defaults to 640, or the fixed
model's native size. Faces are stored as arrays in JSONL and JSON cells in CSV.

### Download outputs, resume, and cleanup

| Path within the dataset | Purpose |
| --- | --- |
| `images/<sample_id>.png` | Original accepted photographs |
| `metadata.csv`, `metadata.jsonl` | IDs, original captions/URLs, paths, dimensions, hashes, face data, provenance |
| `download.sqlite3` and SQLite sidecars | Authoritative attempt/resume records |
| `download_status.json`, `failures.jsonl` | Completion counts and rejected candidates |
| `run_error.json` | Most recent fatal Python exception and traceback |
| `source.json`, `selection_config.json` | Source provenance and frozen settings |
| `candidates.json`, `candidate_records.jsonl` | Candidate pool |
| `prompts/` | Optional whole-collection prompt export |
| `.prepare.lock` | Process lock |

Repeat an interrupted command without `--clean` to resume. Metadata is exported
at normal completion or interruption; SQLite remains authoritative after an
abrupt process kill. A Slurm timeout must also be checked in the Slurm logs.
Only one downloader/preparation process may use an output directory at a time.

`download --clean` removes recognized downloaded images, attempt metadata, and
prompt exports, retaining candidates and source provenance. `metadata --clean`
removes candidate/source files too. Cleanup retains unrelated files, locks, and
the external cache, and refuses symlinked output/image/prompt directories. It
does not touch the separate review database. Do not reset the source photographs
used by an existing frozen experiment: generation and FID validate their hashes.
Prefer a new `--output-dir` for a different collection.

## Manual review gallery

```bash
.venv/bin/python experiments/laion_face/review_laion_face.py
```

The gallery reads the downloaded metadata CSV (or JSONL), including symlinked
datasets, and listens on `http://127.0.0.1:8765`. It needs no GPU or web framework.
Pillow creates cached previews without modifying source photographs. Start it
again with the same arguments after Ctrl+C to resume.

For a cluster server, run this on your own computer and open the local URL:

```bash
ssh -N -L 8765:127.0.0.1:8765 galieraf@login3.rci.cvut.cz
```

Use the SSH host that reaches the running server. VS Code Remote SSH can forward
8765 from the Ports panel instead. If that local port is occupied, forward
`8766:127.0.0.1:8765` and open `http://127.0.0.1:8766`.

- The gallery interface is in English. Exports preserve original captions,
  notes, and tags.
- Open a photo for its original caption, detector boxes/confidence, and source
  metadata. Use the physical keys `A`, `R`, `L`, and `U` to accept, reject,
  defer, or clear a decision.
- Left/right navigates; `B` toggles boxes; `Z` shows original pixel size;
  Ctrl/Cmd+Z undoes the last change in this browser session; Esc closes.
  Letter shortcuts are inactive while typing.
- Notes and comma-separated tags save automatically after a short pause and
  before navigation, or explicitly with the save button. Failed saves keep the
  current photo open. A photo can be accepted only after its image loads.
- Automatic advance follows a successfully saved decision and can be disabled.
  Use status, caption/ID/note/tag search, face-count, face-area, and resolution
  filters; sort by source order, face size, resolution, or latest decision.
  The viewer keeps its navigation list stable while decisions change.
- The default target is 1,000 kept photos; it does not limit how many can be kept.

Reviews are stored in `data/laion_face_reviews.sqlite3`, keyed by the resolved
dataset path and original `sample_id`. Keep this database when moving the
project; it contains the review work and is separate from source metadata and
preview caches. Concurrent edits to one photo produce a revision conflict rather
than silently overwriting a newer decision. Browser undo history is local to
that browser session; decisions persist across restarts.

CSV/JSONL export includes every record of the selected decision status regardless
of active search/face filters. It retains original IDs, captions, paths, face
data, and provenance, adding `review_decision`, `review_note`, `review_tags`,
`review_revision`, and `review_updated_at`. CSV encodes arrays as JSON. Export
does not copy images or renumber `base_prompt_id`.

Custom options include `--dataset`, `--review-db`, `--port`, `--goal`, and
`--cache-dir`. The default preview cache is `.cache/laion_face_gallery/thumbnails`;
it can be rebuilt after deletion while the server is stopped. Keep the review
database on storage supporting SQLite file locks.

## Freeze the first 1,000 keep records

```bash
source scripts/load_env.sh
python experiments/laion_face/prepare_laion_face_experiment.py --dry-run
python experiments/laion_face/prepare_laion_face_experiment.py
```

Alternatively, create `logs/` and submit `sbatch jobs/laion_face/prepare.sbatch`.
Preparation requests no GPU. Its default CPU partition is `cpulong`; override
the partition before the script path if required by your cluster account.

Preparation reads `data/laion_face/metadata.csv` and opens
`data/laion_face_reviews.sqlite3` read-only. Decisions are scoped to the resolved
source dataset path, matching the gallery. It selects the **first 1,000 keep
records in source metadata order**, with no random sampling or renumbering.
It fails if fewer than 1,000 are kept, selected images are missing/changed,
captions are empty, or selected IDs are duplicated.

```text
data/laion_face_keep1k_v1/
  selection.json                  settings, provenance, hashes, selected IDs
  kept_pool.jsonl                 snapshot of all keep records (currently 1,009)
  metadata.csv                    selected 1,000 records with original image paths
  prompts/
    base_prompts.json
    prompts_v2.json               7,000 prompts
    prompt_splits_v2.json         every prompt belongs to test
    components.json               frozen prompt_components_v2.json
```

There is no reference `images/` directory and no image copying or symlinking.
Resolve each `metadata.csv` image path against `selection.json`'s `source_dataset`.
The original downloaded PNG files must remain available there.

Captions, including outer whitespace, are preserved verbatim. Each caption gets
a baseline (`none`) and one version for each of the six existing modifiers:
`detail_quality`, `lighting`, `photographic_style`, `human_anatomy`,
`filename_cue`, and `photographic_imperfections`. Modifiers are appended using
`, `; there is no extra portrait prefix or caption rewriting. The prompt records
also retain the original `sample_id` and source image path.

Re-running preparation validates and reuses the frozen snapshot, even after
gallery decisions change. To select a new dataset, use a new `--output-dir`.
An interrupted preparation without `selection.json` is rejected; choose a new
directory rather than using a partial selection. The source dataset, review
database, components file, and count can be selected with CLI arguments.

## Generate images separately

Check inputs without loading weights, downloading tokenizers, or writing outputs:

```bash
.venv/bin/python experiments/laion_face/generate_laion_face.py --generator SD1.4 +  --output-dir outputs/laion_face_sd14_smoke --dry-run
.venv/bin/python experiments/laion_face/generate_laion_face.py --generator SD3.5 --dry-run
.venv/bin/python experiments/laion_face/generate_laion_face.py --generator FLUX.2_klein_9B --dry-run
```

To validate or resume a saved run, pass its output directory and the settings
recorded in its `run_config.json`.

Create `logs/` **before** calling sbatch. A small GPU trial selects the first
10 complete caption groups (70 images per model):

```bash
mkdir -p logs
sbatch jobs/laion_face/generate_sd14.sbatch --max-base-prompts 10
sbatch jobs/laion_face/generate_sd35.sbatch --max-base-prompts 10
sbatch jobs/laion_face/generate_flux2.sbatch --max-base-prompts 10
```

When the corresponding trial has finished, submit the full generation:

```bash
sbatch jobs/laion_face/generate_sd14.sbatch
sbatch jobs/laion_face/generate_sd35.sbatch
sbatch jobs/laion_face/generate_flux2.sbatch
```

Each model produces 1,000 images per variant, **7,000 images total**, at 512x512.
The default batch size is 2. SD1.4 uses 50 steps/CFG 7.5/FP16; SD3.5 Medium uses
40 steps/CFG 4.5/BF16; FLUX.2 Klein 9B uses 4 steps/CFG 1.0/BF16 with model CPU
offload. SD3.5 and FLUX request an A100. FLUX requires the same Hugging Face
access and cached/authenticated environment as the existing generator.

```text
data/generated/laion_face_keep1k_v1/512/<MODEL>/
  images/p<prompt_id>_s<seed>.png
  metadata.csv
  run_config.json
  token_lengths.csv
  token_summary.json
  generation_status.json
  safety_events.jsonl
  safety_flags.csv
  safety_summary.json
```

`MODEL` is `SD1.4`, `SD3.5`, or `FLUX.2_klein_9B`. The existing `data/generated`
symlink keeps these images on project storage. Metadata records prompts,
categories, base IDs, seeds, and paths. Join `base_prompt_id` to the frozen
reference metadata for the original sample ID and real photograph.

All seven variants share `seed = original base_prompt_id + 1000` within a model.
The same numeric seed across different architectures does not imply identical
latent noise. Completed images are reused and missing/corrupt images are
regenerated after a timeout. The smoke test writes into the full run's directory,
so its images are reused. Two jobs cannot write the same run concurrently.

Before loading generation weights, a tokenizer audit records token lengths and
truncation for **all** prompts. SD1.4 uses its 77-token CLIP limit; SD3.5 records
both 77-token CLIP streams and the 256-token T5 stream; FLUX records its chat
template and 512-token limit. This audit reports pipeline truncation without
rewriting captions. A successful audit is reused on resume.

The current first-1,000 selection was also checked with the real cached
tokenizers: 137 of its 7,000 prompts exceed the CLIP limit in SD1.4 and in each
SD3.5 CLIP stream. None exceed the SD3.5 T5 or FLUX limits. The generation
pipeline applies its normal truncation; inspect `token_lengths.csv` when
interpreting modifier effects on these long captions.

`token_lengths.csv` now includes `modifier_token_count`, `modifier_tokens_kept`,
`modifier_tokens_dropped`, and `modifier_status` (`none`, `full`, `partial`, or
`missing`). Counts use offsets from the actual full and truncated tokenizer
inputs, including FLUX chat formatting. For the current SD1.4 selection, the
137 truncations comprise 10 baselines, 67 partially retained modifiers, and
60 completely missing modifiers. These numbers describe all 7,000 planned
prompts; none of the first 70 prompts is truncated. SD3.5 has the same CLIP
truncations, while its T5 stream retains the full prompts. Captions stay verbatim;
the audit does not automatically exclude long prompts from evaluation.

`run_config.json` freezes input hashes, engine source hash, model, dimensions,
steps, guidance, batch size, dtype, offload, seed offset, package versions, and
SD1.4's safety-checker setting.
Changing these settings requires a new output directory. The smoke-test limit
is deliberately excluded from the configuration. CLI options include
`--experiment-dir`, `--output-dir`, `--batch-size`, `--width`, `--height`,
`--num-inference-steps`, `--guidance-scale`, `--seed-offset`, and SD1.4-only
`--disable-safety-checker`.

### NSFW flags and blocking reports

After every newly saved image, `safety_events.jsonl` records the pipeline's
`nsfw_content_detected` flag and the saved image hash. On completion, interruption,
or resume, this journal produces one current record per completed image in
`safety_flags.csv` and aggregate statistics in `safety_summary.json`.

Statuses are `blocked` (pipeline flag true), `passed` (pipeline flag false), and
`not_available` (the pipeline did not supply a flag). In the current setup SD1.4
has an internal safety checker; SD3.5 and FLUX do not return this flag. A missing
flag stays null and is not treated as a negative classification.

To generate SD1.4 images without its post-generation NSFW checker, use the
explicit option below. The checker is enabled by default. With this option the
default output is a separate `512/SD1.4_no_safety_checker/` run, keeping the
existing checked images and scores available. No directory deletion is needed.

```bash
# Check inputs and the destination without generating images.
.venv/bin/python experiments/laion_face/generate_laion_face.py \
  --generator SD1.4 --disable-safety-checker --dry-run

# Submit a trial, then submit the full run after the trial finishes.
sbatch jobs/laion_face/generate_sd14.sbatch --disable-safety-checker --max-base-prompts 10
sbatch jobs/laion_face/generate_sd14.sbatch --disable-safety-checker
```

This loads the pipeline with `safety_checker=None` and
`requires_safety_checker=False`. Captions, seeds, steps, guidance, and dimensions
are unchanged. The run records `safety_checker: "disabled"` in `run_config.json`.
Image records have status `disabled`, `nsfw_detected: null`, and source
`pipeline_safety_checker_disabled`; these images are not counted as checked or
passed. The summary includes `n_safety_checker_disabled`. Disabling the checker
does not restore old black PNGs, so the separate run generates all seven variants
again. Resuming with a different checker setting in the same directory is rejected.

When that run is complete, evaluate it separately:

```bash
sbatch jobs/laion_face/evaluate_fid.sbatch SD1.4 \
  --generated-dir data/generated/laion_face_keep1k_v1/512/SD1.4_no_safety_checker \
  --output-dir outputs/laion_face_keep1k_v1/512/SD1.4_no_safety_checker
```

The usual full-group FID validation remains in place. With a disabled checker,
there are no automatic NSFW exclusions or claims that images passed a check.

The summary includes the number/fraction of observed blocked or suspected-blocked
images overall and by category, confirmed pipeline blocks, flag coverage, and
the number/fraction of observed caption groups excluded from FID. Rates use the
images actually completed, rather than the full 7,000 planned images. A separate
pipeline block fraction uses only images with explicit true/false flags; it is
null when no such flags are available.

The old smoke-test images predate flag recording. Their exact model flags cannot
be recovered from PNGs. Reports label an old all-black image `legacy_black` and
conservatively exclude its caption group; other old images are
`legacy_unrecorded`. Both keep the original flag null. These inferred cases are
counted separately from confirmed pipeline flags. Existing images are preserved.

Refresh reports for the existing SD1.4 smoke test without GPU generation:

```bash
source scripts/load_env.sh
python experiments/laion_face/generate_laion_face.py --generator SD1.4 --reports-only
```

The token audit uses cached tokenizer files or downloads them if needed. Complete
tokenizers are already cached in this project. `--reports-only` requires an
existing run, takes the usual run locks, and does not load generation weights.
Ordinary generation also refreshes reports automatically. The three known
pre-tracking engine fingerprints can migrate to the observer-only update while
preserving every sampling setting; the known native-flag SD1.4 revision also
migrates as checker-enabled. `previous_generator_script_sha256` records
the old engine fingerprint in `run_config.json`. Other setting/version changes
still require a new output directory.

## Calculate FID/KID later

Install the combined [requirements.txt](requirements.txt) as described in
[Environment](#environment) before the first evaluation.

After a model has all 7,000 images, validate its complete groups without clean-fid
or a GPU (example for SD1.4):

```bash
.venv/bin/python experiments/laion_face/evaluate_laion_face_fid.py \
  --generated-dir data/generated/laion_face_keep1k_v1/512/SD1.4 \
  --output-dir outputs/laion_face_keep1k_v1/512/SD1.4 --dry-run
```

Submit evaluation independently when ready:

```bash
sbatch jobs/laion_face/evaluate_fid.sbatch SD1.4
sbatch jobs/laion_face/evaluate_fid.sbatch SD3.5
sbatch jobs/laion_face/evaluate_fid.sbatch FLUX.2_klein_9B
```

The evaluator reads exactly the selected 1,000 full reference images and checks
that every category has exactly one generated image per reference ID, matching
the prompts, model, seed, and dimensions. It calculates seven separate FID/KID
comparisons per model. It does not combine categories into one distribution.

Before extracting features, any blocked variant (including baseline) excludes
its entire `base_prompt_id` group: all seven synthetic images and the associated
real photograph. Old `legacy_black` images trigger the same conservative
exclusion. Every category is evaluated against the same retained real set and
the same retained base IDs, with at least two images per set required. Images
are not deleted. Complete generation coverage is checked before filtering;
missing outputs cannot be hidden by an excluded group.

`excluded_groups.json` records the excluded IDs and triggering categories/statuses.
`scores.csv` adds `n_reference_before_filter` and `n_excluded_groups` beside the
actual `n_real`/`n_generated` counts. This is a conditional FID/KID on groups that
survived the block filter, so retain the blocking statistics alongside the metric.
Separate model runs can exclude different groups. For direct cross-model
comparison, pass the other complete model directories with repeatable
`--safety-peer-dir` arguments to every evaluation job. The union of blocked
groups is then excluded from each model, producing common retained base IDs.
For example, append the SD3.5 and FLUX directories to the SD1.4 FID command:

```bash
sbatch jobs/laion_face/evaluate_fid.sbatch SD1.4 \
  --safety-peer-dir data/generated/laion_face_keep1k_v1/512/SD3.5 \
  --safety-peer-dir data/generated/laion_face_keep1k_v1/512/FLUX.2_klein_9B
```

For the SD3.5 job supply SD1.4 and FLUX as peers; for FLUX supply SD1.4 and
SD3.5. All peer runs must be complete and match the same frozen selection and
seed offset. With no peer arguments, filtering uses the current model alone.

The protocol is [clean-fid](https://github.com/GaParmar/clean-fid), Inception-v3,
`mode="clean"`, full RGB images, PIL bicubic resize to 299x299, no face crop,
and no preliminary reference resize to 512x512. Generated images remain lossless
PNG. FID uses the standard Gaussian distance with a SciPy-compatible `sqrtm`
call. KID uses seed 42, 100 subsets, and subset size `min(1000, image_count)`.

Results are saved in `outputs/laion_face_keep1k_v1/512/<MODEL>/scores.csv` and
`config.json`. The CSV includes FID, raw KID, counts, and deltas calculated as
`modifier - baseline`; negative deltas mean lower distance. The configuration
records versions, image hashes, and processing settings.

Inception features are shared under
`data/laion_face_keep1k_v1/.cache/clean_fid/`, keyed by ordered image content
hashes and feature-extraction settings. No temporary image directories or
symlinks are needed. Reference features are reused across model evaluations;
generated features are reused for FID/KID and after interruptions. Repeat the
same evaluation command to reuse caches and regenerate the reports. A changed
configuration or image set requires a new results directory. `--cache-dir`
can move the cache to another filesystem.

For another selection or resolution, pass explicit `--reference-dir`,
`--generated-dir`, and `--output-dir` to the evaluation sbatch script.

At 1,000 images, interpret FID as an exploratory measurement and retain KID
alongside it. Both measure full-image distribution similarity, including
background and composition; neither directly measures caption adherence or
isolated face realism. Generation resolution and the real images' varying
aspect ratios remain part of this fixed protocol.

## Paired CLIP distances: calculate first, plot later

This is a separate experiment from FID/KID and CLIP prompt correspondence.
For each generated image, join its `base_prompt_id` to **its own** real photo
and original LAION caption. Encode all three using OpenAI CLIP ViT-B/32:
both photos use the image encoder, and the original caption uses the text
encoder. Modifier-expanded generation prompts are never encoded here.
Normalize embeddings to unit length in float32 and calculate:

```text
x = 1 - dot(generated_image_embedding, real_photo_embedding)
y = 1 - dot(generated_image_embedding, original_caption_embedding)
```

These are paired cosine distances in [0, 2], with lower values meaning closer
embeddings. There is no all-to-all comparison or sorting the two axes
independently. The same 1,000 real-photo/caption pairs are used in every category
and model, including `none`. With three generators and seven categories, the
result is 21,000 paired rows and 21 scatter plots with 1,000 points each.
Real-photo and caption embeddings are shared across all groups.

Use the existing `.venv` with OpenAI `clip`, PyTorch, torchvision, NumPy, Pillow,
pandas, SciPy and matplotlib, as for the existing CLIP evaluation. Plotting
requires only NumPy, pandas, SciPy and matplotlib; it does not import PyTorch
or CLIP, download weights, or open source images.

### Stage 1: embeddings and distances

Run these commands yourself when generation is complete. Nothing is submitted
automatically. From the repository root:

```bash
# Optional: validate all complete groups and audit token lengths; no inference/writes.
.venv/bin/python experiments/laion_face/evaluate_laion_face_clip_distances.py --dry-run

# Calculate embeddings/distances for all three models, without plotting.
mkdir -p logs
sbatch jobs/laion_face/evaluate_clip_distances.sbatch

# Alternatively, run directly inside a GPU allocation.
.venv/bin/python experiments/laion_face/evaluate_laion_face_clip_distances.py --device cuda
```

The default inputs are `data/laion_face_keep1k_v1` and the three complete runs
under `data/generated/laion_face_keep1k_v1/512/{SD1.4,SD3.5,FLUX.2_klein_9B}`.
Missing/incomplete model runs cause an error. Metadata, prompts, seeds, image
dimensions and the frozen reference hashes are validated using the existing
experiment checks. The default requires exactly 1,000 references; use
`--expected-count N` only for an intentionally different frozen experiment.

To select explicit runs, including SD1.4 without its generation safety checker:

```bash
sbatch jobs/laion_face/evaluate_clip_distances.sbatch \
  --generated-dirs \
    data/generated/laion_face_keep1k_v1/512/SD1.4_no_safety_checker \
    data/generated/laion_face_keep1k_v1/512/SD3.5 \
    data/generated/laion_face_keep1k_v1/512/FLUX.2_klein_9B \
  --output-dir outputs/laion_face_keep1k_v1/512/clip_distances_no_checker
```

Each directory name is its `generator` label, so checked and unchecked SD1.4
runs stay distinct. There is no automatic block filtering: all 1,000 pairs are
retained as requested. `safety_status` records the existing pipeline/legacy
status, and blocked or suspected-black images appear as orange crosses in the
plots. Such images are included in regression statistics. For an experiment
using the unchecked run, explicitly select that run as above.

CLIP has a 77-token context. By default, only overlong original captions are
truncated using the official tokenizer, keeping all 1,000 reference pairs.
`caption_audit.csv` records every original caption, its `caption_truncated`
flag, and encoded token count including start/end tokens. Exact token IDs are
saved with the caption embeddings. The original caption string stays intact
in the audit and distance CSV. `--long-captions error` instead stops before
loading weights if any caption exceeds the limit.

Weights are loaded only when uncached embeddings need to be calculated.
Missing weights are downloaded to `models/evaluation_cache/clip/ViT-B-32.pt`;
the existing `~/.cache/clip/ViT-B-32.pt` is also reused. `--offline` forbids
weight downloads and checks the checkpoint checksum. CUDA uses OpenAI CLIP's
native mixed FP16/FP32 policy; CPU uses FP32. Both use default RGB preprocessing
and center cropping. This measures full-image content, with no separate face crop.

The default results directory is
`outputs/laion_face_keep1k_v1/512/clip_distances/`:

```text
run_config.json
caption_audit.csv
per_image_distances.csv
embeddings/
  real_images.npz
  original_captions.npz
  generated/<run>/<category>.npz
```

Every NPZ contains `embeddings`, `base_prompt_ids`, and `sample_ids` in matching
row order; the caption archive additionally contains `token_ids`. Load using
`np.load(path, allow_pickle=False)`. The distance CSV contains both distances,
model/run/category, IDs, seed, image paths, original caption, truncation flag
and generation safety status.

Batch embeddings are cached under the reference directory's
`.cache/clip_distances/` (override with `--cache-dir`). Keys include ordered
image-content/text hashes, modality, model/checkpoint, preprocessing, device,
batch size, package versions and implementation fingerprints. Rerun the same
command after interruption to reuse completed batches. Complete NPZ files and
the final CSV are written atomically. Changed inputs or settings require a new
`--output-dir`; do not launch two jobs writing the same results directory.

### Stage 2: plots from the saved CSV

After Stage 1 finishes:

```bash
MPLCONFIGDIR=/tmp/t2i-clip-plots .venv/bin/python \
  experiments/laion_face/plot_laion_face_clip_distances.py

# For custom Stage 1 output, provide both paths explicitly.
MPLCONFIGDIR=/tmp/t2i-clip-plots .venv/bin/python \
  experiments/laion_face/plot_laion_face_clip_distances.py \
  --input-csv outputs/laion_face_keep1k_v1/512/clip_distances_no_checker/per_image_distances.csv \
  --output-dir outputs/laion_face_keep1k_v1/512/clip_distances_no_checker/plots
```

Plots are saved as `<run>/<model>/<category>_scatter.png` (300 dpi) and PDF,
with a combined `all_scatter_plots.pdf`. All plots use common axis limits.
Each point is one matched triple: X is generated-to-real-photo distance, Y is
generated-to-original-caption distance. Each plot shows an ordinary least
squares fit with intercept, Pearson r, Spearman rho, R², and the caption
truncation count. The dotted `y=x` line is only a visual reference.
`summary.csv` also saves slope, intercept, residual RMSE and flagged-image
counts; `plot_index.csv` lists the standalone files. Constant axes produce
undefined correlations/R², represented as empty summary cells.

Linearity is a hypothesis to test. CLIP does not guarantee points will lie on
a line or that image/image and image/text distances have equal scales. The
regression includes all matched samples; no outliers are silently removed.

Synthetic CPU tests, without pretrained weights or dataset evaluation:

```bash
MPLCONFIGDIR=/tmp/t2i-clip-tests .venv/bin/python -m unittest discover \
  -s tests -p 'test_laion_face_clip_distances.py'
```

## VGG-16 kNN precision and recall

This implements the original **VGG-16 variant** of the collection-level k-NN
precision/recall method in [Kynkaanniemi et al., NeurIPS 2019, section 2](https://proceedings.neurips.cc/paper_files/paper/2019/file/0234c510bc6d908b28c70ff313743079-Paper.pdf).
It evaluates existing images only. It never invokes generation, repairs images,
renames files, rewrites prompts, or updates the frozen selection.

Every `(run, model, modifier)` is a separate generated collection. With the current
data this gives **21 conditions**, each with 1,000 generated images. Every one is
compared with the **same full set of 1,000 real photos** from
`data/laion_face_keep1k_v1/selection.json` and `metadata.csv`, not with all 7,000
downloaded photos. Baselines (`none`) are evaluated independently as well.
The reference manifest hash is identical in every result row and stability repeat.

Models are discovered from immediate child directories of
`data/generated/laion_face_keep1k_v1/512/` containing `run_config.json` and
`metadata.csv`. Model identifiers come from those files, without a hard-coded model
list. Modifiers and the expected per-ID coverage come from the frozen
`components.json` and `prompts_v2.json`. `--generated-dirs DIR ...` overrides discovery.
Distinct runs of one model remain separate and use their own baseline.

The joined manifests preserve string `real_id = sample_id`, original
`base_prompt_id`, `prompt_id`, original caption, complete generation prompt,
modifier text, model/run, generation seed, image paths and SHA-256 hashes.
Generation settings are copied into the evaluation config. IDs are not renumbered.
`token_lengths.csv` and existing `safety_flags.csv` are audited and recorded when
available; neither changes the evaluated reference. A missing safety flag means
unrecorded, not passed. Duplicate content is reported and retained; duplicate IDs,
contradictory prompts/seeds/models, changed real images or a different reference
selection stop evaluation.

### Feature protocol

The implementation uses the existing PyTorch 2.5.1 / torchvision 0.20.1 environment:

- Extractor: `torchvision.models.vgg16`, **without batch normalization**.
- Weights: explicit `VGG16_Weights.IMAGENET1K_V1`, file
  `vgg16-397923af.pth` from `https://download.pytorch.org/models/`.
  The official `397923af` SHA-256 prefix is verified and the actual full digest is
  saved. The ambiguous `DEFAULT` and convolution-only `IMAGENET1K_FEATURES` weights
  are not used.
- Layer: 4,096-dimensional **ReLU after the second fully connected layer**,
  `classifier[4]` / `classifier[:5]`. In torchvision, `classifier[3]` is the raw
  second `Linear` output before ReLU, and `classifier[6]` produces class logits.
  Tests explicitly distinguish these outputs, including negative pre-ReLU values.
- Both collections: convert stored pixels to RGB; resize the shorter side to 256
  with bilinear interpolation and antialiasing; center crop 224×224; divide by 255;
  normalize with mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`.
  No face detection/crop, augmentation or automatic EXIF transpose is applied.
- `eval()` and inference mode; dropout disabled; FP32 features, no autocast,
  L2 normalization, PCA or whitening. TF32 is disabled; deterministic PyTorch
  algorithms are enabled. Device, package versions and implementation hashes are saved.

This is a reproducible PyTorch implementation of the paper's **VGG-16 method**,
not a claim of numerical equivalence with the authors' historical
[TensorFlow `vgg16.pkl` extractor](https://github.com/kynkaat/improved-precision-and-recall-metric/blob/master/utils.py).
Its weights and preprocessing differ. Published scores using other extractors
or that artifact must not be treated as directly interchangeable. The pinned
torchvision layer and transforms are documented in its
[source](https://github.com/pytorch/vision/blob/v0.20.1/torchvision/models/vgg.py)
and [model documentation](https://docs.pytorch.org/vision/0.20/models/generated/torchvision.models.vgg16.html).

### Calculation and memory

For every real vector, find its kth nearest **other row** among real vectors;
do the same independently within each generated condition. Other rows with
identical vectors remain legitimate zero-distance neighbors.

`precision` is the fraction of generated vectors inside at least one real k-NN
hypersphere. `recall` is the fraction of real vectors inside at least one generated
k-NN hypersphere. Boundaries are included (`distance <= radius`). These operations
query the entire opposite collection, regardless of paired IDs.

Distance is Euclidean. For numerical stability, SciPy `cdist` calculates squared
Euclidean distances in float64; squared distances and squared radii are compared
directly, which defines the same hyperspheres. Default `k=3`; `--k 3 5 10` computes
all three choices using the same extracted features. Every collection must have
more than `max(k)` rows.

Distance computation is blocked in both axes (`--chunk-size 256` by default),
maintaining only the nearest `max(k)` distances per active row and membership
flags. It does not allocate a full N×M matrix or an N×M×4096 difference tensor.
The default distance block is 0.5 MiB, excluding feature inputs and temporary
top-k buffers. A 1,000×4096 FP32 feature collection is about 15.6 MiB.

Features are extracted in batches (`--batch-size 16`) into a separate resumable,
content-addressed `.npy` cache, then read through memory maps. Reference features
and radii are shared by every condition. Cache keys include ordered content hashes,
feature protocol and extraction batch size; raw feature magnitudes are preserved.
Default feature/weight caches are under `.cache/laion_face_precision_recall/`.
The cache does not reuse normalized CLIP embeddings or Inception features.

### Baseline deltas, missing images and paired stability

For each run and k, save `delta_precision = precision(modifier) - precision(none)`
and the analogous recall delta. These subtract collection-level scores; they are
not averages of paired image distances.

The default missing policy is `error`: inventory generated files, save the audit,
and stop before loading weights if any expected generated image is absent,
unreadable, incorrectly sized or missing from metadata. `--missing-policy skip`
explicitly permits those omissions. It evaluates every available image of each
condition, retains all 1,000 real images, records every excluded ID/path/reason,
and marks unequal generated counts or different IDs from baseline. Unlisted image
files are reported and never silently added. No missing image is regenerated.

For paired conditions, the additional stability calculation defaults to 100
repeats at fraction 0.8. Each repeat selects the **same generated base_prompt_ids
without replacement across all conditions** (800 IDs with complete current data).
Generated manifolds are rebuilt in each repeat. The real reference remains all
1,000 images, so this assesses stability conditional on this particular reference.
With missing data, draws use the intersection of available IDs across all selected
conditions, whose size and exact IDs are saved. That reduced subset must also
contain more than `max(k)` images. `--paired-repeats 0` disables this additional
calculation; `--paired-fraction` controls its size.

Saved 5th/50th/95th percentiles describe sensitivity at a smaller generated sample
size. They are **not bootstrap confidence intervals**, new observations, or a
replacement for the primary scores on all available generated images. Numeric
generation seeds match across modifiers within each current run; the same seed
across architectures does not imply the same latent noise. `--seed 42` controls
evaluation/subsampling and is saved separately from image generation seeds.

The current SD1.4 collection contains 10 IDs with byte-identical baseline and all
six modifier versions, consistent with complete modifier truncation. Existing
tokenizer audits show 137 truncated prompts in SD1.4 and each SD3.5 CLIP stream;
SD3.5's T5 and FLUX retain the full prompts. These images remain in the primary
evaluation, with their metadata and duplicate-content audit intact.

### Commands and output

Validate inputs without weights, feature extraction, downloads, caches or output
writes (this reads and decodes the images and verifies their hashes):

```bash
source scripts/load_env.sh
python experiments/laion_face/evaluate_laion_face_precision_recall.py --dry-run
```

Run all discovered conditions, k=3/5/10 and the default paired stability analysis:

```bash
sbatch jobs/laion_face/evaluate_precision_recall.sbatch --k 3 5 10
```

For primary scores only, or a direct CPU run:

```bash
.venv/bin/python experiments/laion_face/evaluate_laion_face_precision_recall.py \
  --device cpu --k 3 5 10 --paired-repeats 0
```

On the first actual evaluation, the pinned VGG checkpoint is downloaded if absent.
For offline use, place that file in `--weights-dir DIR` and pass `--offline`.
Jobs use the existing NumPy, SciPy, torch, torchvision and Pillow dependencies;
no additional packages or TensorFlow are required. The Slurm job configures CUDA
for feature extraction; exact distance computation runs on CPU.
Repeated stability evaluation can take substantially longer than primary scores.

Outputs default to `outputs/laion_face_keep1k_v1/512/precision_recall/`:

- `scores.csv`: one row per condition/k, model, modifier, baseline/modifier status,
  precision, recall, both baseline deltas, real/generated counts, reference hash,
  VGG checkpoint/digest/layer/preprocessing, Euclidean distance, evaluation seed,
  comparability flags and the condition's excluded images.
- `reference_manifest.csv`, `generated_manifest.csv`, `conditions.json`: ordered
  image correspondence and condition metadata. `run_config.json` freezes inputs,
  generator configs, feature protocol, sampling settings and code hashes.
- `audit.json`: missing/discarded/unlisted images and exact content duplicates.
- `paired_scores.csv`, `paired_summary.csv`, `paired_draws.json`: repeated scores
  and deltas, stability quantiles, the common ID universe and exact shared draws.
- `status.json`: completion of primary and paired phases. Primary scores are
  saved before the potentially longer stability phase.

Restarting with the same inputs/settings reuses completed feature batches. Changed
inputs, checkpoints, settings or code require a new output directory. Output and
cache destinations inside an input dataset are rejected. Source images are opened
read-only; tests verify that their contents and metadata remain unchanged.

Interpretation limits: the metric depends on this selected LAION-FACE reference.
With only 1,000 real images, use scores primarily for comparative analysis.
Precision is not a direct measure of prompt alignment, photorealism or human
preference; recall is not a direct measure of within-prompt diversity. Model and
modifier comparisons require the same reference and comparable generated counts.
Paired IDs preserve experimental correspondence for stability analysis and do not
replace collection-level precision/recall.

Relevant synthetic CPU tests (no pretrained weights, dataset evaluation or downloads):

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/python -B -m unittest discover -s tests -p 'test_*precision_recall.py' -v
```

## Whole-collection prompt export and older experiments

`prepare_laion_face.py prompts` still exports every downloaded photograph for
older experiments. It requires a completed download and verifies image hashes:

```bash
.venv/bin/python experiments/laion_face/prepare_laion_face.py prompts
```

This export uses `data/prompts/prompt_components_v2.json`, writes prompts under
the dataset's `prompts/`, and gives every sample split `test`. It trims outer
caption whitespace in prompts, retaining the original caption in metadata.
The manually selected experiment above preserves captions verbatim and uses
its own frozen reference list instead. Existing differing prompt exports are
not overwritten. Older downloader-based FID experiments remain supported by
passing their dataset explicitly as `--reference-dir`.

## CPU verification

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_laion_face_experiment.py'
.venv/bin/python -m unittest discover -s tests -p 'test_laion_face_safety.py'
.venv/bin/python -m unittest discover -s tests -p 'test_prepare_laion_face.py'
.venv/bin/python -m unittest discover -s tests -p 'test_review_laion_face.py'
.venv/bin/python -m unittest discover -s tests -p 'test_sd_generation_batching.py'
```
