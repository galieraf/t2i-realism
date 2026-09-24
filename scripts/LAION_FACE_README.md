# LAION-Face: 5,000 reference images and caption/modifier experiments

Run commands from the project root, using the existing `.venv`. No GPU is needed
for metadata preparation or image downloading.

## Source and selection

Only the official [FacePerceiver/LAION-Face repository](https://github.com/FacePerceiver/LAION-Face)
and [FacePerceiver/laion-face](https://huggingface.co/datasets/FacePerceiver/laion-face)
are used. The script downloads `laion_face_ids.pth` from that dataset and
follows the repository's `convert_parquet.py` mapping exactly: each original
LAION-400M Parquet part from the README's `the-eye.eu` URL is filtered by its
corresponding official ID split, retaining the original `URL` and `TEXT`.
No unofficial LAION-Face mirror is used.

This is a reproducible sample from one official ID split and URLs that still
work, **not a uniform sample of all 50 million images**. The original `TEXT` captions are retained;
they are not BLIP captions and are not rewritten. The default download accepts
static decodable images whose shorter side is at least 256 pixels. It applies
EXIF orientation, converts to RGB and saves lossless PNG at native dimensions.
There is no face alignment, cropping, aesthetic ranking, or new face detector.
Exact duplicate decoded pixels, URLs and IDs are excluded; near-duplicates are
not detected. Inspect a sample of images and captions before generating images:
an original face detection does not guarantee an individual photographic portrait
or a caption that describes that face. URLs may now serve different content.

## Prepare metadata (once)

```bash
.venv/bin/python -m pip install -r requirements-laion-face.txt
.venv/bin/python scripts/prepare_laion_face.py metadata --seed 42
```

This downloads only source metadata/IDs into `.cache/laion_face`, never the full
image dataset. It streams the Parquet rows and retains the 50,000 smallest
`SHA256(seed:SAMPLE_ID)` values with seed 42, creating a fixed candidate order.
The default output is `data/laion_face_5k/`.

Already downloaded original files can be used with:

```bash
.venv/bin/python scripts/prepare_laion_face.py metadata \
  --parquet /path/to/original_laion_part.parquet \
  --face-ids /path/to/laion_face_ids.pth --shard 0
```

For a different selection use a new `--output-dir`. With `--parquet`, the file
must be an original LAION-400M part and `--shard` selects the matching ID split.

## Validate on 10 images, then download 5,000

```bash
.venv/bin/python scripts/prepare_laion_face.py download --count 10
.venv/bin/python scripts/prepare_laion_face.py download --count 5000
```

Re-run the same command to resume. SQLite records every completed attempt;
the selected images are checksum-verified on resume. Failed URLs are not retried
on resume, preventing an earlier failure from changing the selected order later.
Downloads run concurrently but results are accepted in candidate order.
The command stops at exactly 5,000 successful unique images and never exports
generation prompts for an incomplete reference set.

For a bounded first run, add `--max-attempts 32`. If fewer than 5,000 images are
available, the command exits nonzero with an "Incomplete" message; this is
expected for a bounded run. Re-run without that limit to continue.
The defaults are eight workers, 10-second connection/read timeouts, at most
20 MB per response, and a 256-pixel minimum side. Selection settings are frozen
in `selection_config.json`; change them only in a new output directory.
If all 50,000 candidates are exhausted, prepare a larger candidate pool in a
new directory with `metadata --candidates 100000`.

Outputs:

- `images/*.png`: reference images, one file per original sample ID.
- `metadata.csv`: base prompt ID, sample ID, URL, original caption, relative image
  path, dimensions, PNG/source/pixel hashes and original NSFW/license metadata.
- `source.json`, `selection_config.json`, `candidates.json`: selection provenance.
- `download.sqlite3`: resumable attempt log; keep with the dataset.
- `failures.jsonl`, `download_status.json`: failures and completion status.

`metadata.csv` is refreshed at normal completion or interruption; SQLite is the
authoritative progress log after an abrupt process termination. Only run one
preparation process per output directory (enforced by a file lock).

## Export baseline and modifier prompts

```bash
.venv/bin/python scripts/prepare_laion_face.py prompts
```

This uses the existing `data/prompts/prompt_components_v2.json` and the project's
existing prompt builder: one baseline plus six individual modifiers, giving
35,000 prompts per generator. No additional portrait prefix is inserted.
The builder trims outer caption whitespace; the original text remains in CSV.
All samples have split `test`, since this is an evaluation reference, and the
existing generators use `seed = base_prompt_id + seed_offset` for every variant.
The `prompts/` directory includes baseline prompts, expanded prompts, splits and
a frozen copy of the modifiers. Existing differing prompts are not overwritten.

## Generate in separate output directories

Use existing Slurm jobs; pass these flags for **each** model. Example for SD1.4:

```bash
sbatch scripts/SD1.4_prompt_v2/run_generation.sbatch \
  --prompts data/laion_face_5k/prompts/prompts_v2.json \
  --splits data/laion_face_5k/prompts/prompt_splits_v2.json \
  --output-dir data/generated/SD1.4_laion_face_5k \
  --seed-offset 1000
```

For SD3.5 use `scripts/SD3.5_prompt_v2/run_generation.sbatch` and output
`data/generated/SD3.5_laion_face_5k`. For FLUX use
`scripts/FLUX.2_klein_9B_prompt_v2/run_generation.sbatch` and output
`data/generated/FLUX.2_klein_9B_laion_face_5k`. For a generation smoke test add
`--limit-prompts 7`, then resume without it. Do not reuse old prompt-v2 output
directories: their prompt IDs refer to a different experiment.

## FID / KID after generation

Install `clean-fid` in the evaluation environment. The first real calculation
downloads Inception weights and should run inside a GPU allocation; the
`--dry-run` only validates local inputs and needs neither clean-fid nor a GPU.

```bash
.venv/bin/python scripts/evaluate_laion_face_fid.py \
  --generated-dir data/generated/SD1.4_laion_face_5k \
  --output-dir outputs/SD1.4_laion_face_5k_fid \
  --dry-run

.venv/bin/python -m pip install clean-fid
.venv/bin/python scripts/evaluate_laion_face_fid.py \
  --generated-dir data/generated/SD1.4_laion_face_5k \
  --output-dir outputs/SD1.4_laion_face_5k_fid
```

The evaluator checks matching prompts, one generated image per reference ID per
category, all categories present, and a single selected seed offset. It uses
full images, Inception features and `mode="clean"` with clean-fid's default resize
on both sides. Temporary directories contain symlinks, not duplicate image data.
It outputs `scores.csv` with FID, raw KID and differences from each model's
baseline (`modifier - baseline`). `config.json` records metadata checksums,
the clean-fid version and the evaluation settings. Use the same environment
for all comparisons. KID uses a fixed NumPy seed of 42 for each category.

This protocol measures full-image distribution similarity; it does not isolate
face realism or caption adherence. Do not compare its numbers directly with
published FID-50k. Keep the same reference set and group sizes throughout.

## Local verification

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_prepare_laion_face.py'
```

Tests cover official-ID filtering, deterministic candidate order, interrupted
downloads, failures, duplicate removal, configuration/checksum guards, prompt
compatibility with all three generators, and rejection of incomplete or
duplicate FID groups. They use synthetic fixtures, not real web downloads.
