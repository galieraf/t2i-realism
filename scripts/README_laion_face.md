# LAION-Face downloader

`prepare_laion_face.py` has three stages: `metadata` selects official LAION-Face
IDs and their original LAION URLs/captions; `download` fetches and validates the
images; `prompts` optionally exports those captions for the existing generators.
The download stage retains its concurrency, candidate ordering, duplicate checks,
byte/time limits, and SQLite resume tracking.

Downloads must decode successfully and have **width >= 512 and height >= 512**.
Images exceeding Pillow's decoder pixel limit are rejected before pixel decoding,
independently of warning filters in concurrent download workers.
`--min-side` defaults to 512 and can raise this threshold. Images receive EXIF
orientation correction and RGB conversion and are saved as lossless PNGs without
resizing or cropping. Original captions are preserved verbatim, including
whitespace. Face detection is optional, enabled only by `--face-model`.

## Pilot runs

Use the existing candidate pool for a fresh 500-image pilot in the current output:

```bash
.venv/bin/python scripts/prepare_laion_face.py download \
  --output-dir data/laion_face --count 500 --clean
```

After that, a normal run resumes without deleting anything. `--count` is the
target number of accepted images, rather than the number of URLs attempted:

```bash
.venv/bin/python scripts/prepare_laion_face.py download \
  --output-dir data/laion_face --count 500
```

Use `--count 1000` to extend the same pilot to 1,000 accepted images.
`--max-attempts 3000` optionally bounds URL attempts in a single invocation;
an incomplete run exits with a message and can be resumed. A previous run using
the old 256-pixel setting needs `--clean` or a different output directory.

To start with empty generated output and rebuild candidates too:

```bash
.venv/bin/python scripts/prepare_laion_face.py metadata \
  --output-dir data/laion_face --candidates 50000 --clean
.venv/bin/python scripts/prepare_laion_face.py download \
  --output-dir data/laion_face --count 500
```

The metadata stage streams all 32 original metadata shards; it can take much
longer than the pilot download. Reusing the existing candidate pool avoids this
work. An unused `--output-dir` also starts fresh without requiring `--clean`.

## Generated files and cleanup

The existing dataset directory is `data/laion_face/`. These are downloader
outputs that may safely be removed when no downloader is running:

| Path within the output directory | Purpose |
| --- | --- |
| `images/<sample_id>.png` | Accepted images |
| `metadata.csv` | Accepted image ID, URL, original caption, filename, dimensions, hashes, and status |
| `metadata.jsonl` | The same accepted records with native nested face data when detection is enabled |
| `failures.jsonl` | Rejected ID, URL, original caption, status, error, and available dimensions; unknown dimensions are null |
| `download.sqlite3` | Resume/attempt records |
| `download.sqlite3-journal`, `download.sqlite3-wal`, `download.sqlite3-shm` | SQLite sidecars, if present |
| `download_status.json` | Accepted/attempted/failed counts and completion state |
| `run_error.json` | Most recent fatal Python exception and traceback, if a run failed |
| `selection_config.json` | Generated download settings |
| `candidates.json`, `candidate_records.jsonl` | Prepared candidate pool |
| `source.json` | Generated source provenance |
| `prompts/base_prompts.json`, `prompts/prompts_v2.json`, `prompts/prompt_splits_v2.json`, `prompts/components.json` | Optional generated prompt exports |
| `.prepare.lock` | Process lock; remove only when no downloader is running |

Recognized `.tmp` files alongside the listed outputs are also generated files.
`download --clean` removes images, attempt metadata, and prompt exports but keeps
the candidate/source files. `metadata --clean` removes those candidate/source
files too. Both retain the lock, unrelated files, and external caches. Cleanup
does not recursively remove directories; it removes `images/` and `prompts/`
only if empty, and refuses symlinked output/image/prompt directories.

The separate `.cache/laion_face/` holds reusable downloaded source material,
including the official ID checkpoint and temporary metadata shards under
`laion400m-meta/`. Completed deployment shards are already removed by the metadata
stage. This cache is not part of a dataset reset. Leave `scripts/`, `src/`,
`tests/`, `configs/`, dependency files, and `data/prompts/` in place; the latter
contains the project prompt-component configuration, distinct from generated
`data/laion_face/prompts/components.json`.

## Optional SCRFD face detection

Activate the Python environment used for downloads before installing dependencies.
For the project's existing `.venv`, the same dependencies support CPU and CUDA:

```bash
source .venv/bin/activate
python -m pip install -r requirements-laion-face-detector.txt
```

Supply a local SCRFD ONNX detection model. The official
[SCRFD repository](https://github.com/deepinsight/insightface/tree/master/detection/scrfd)
lists pretrained models and ONNX export instructions. A ready-to-use
`scrfd_10g_bnkps.onnx` is also distributed with
[ByteDance InfiniteYou](https://huggingface.co/ByteDance/InfiniteYou/blob/main/supports/insightface/models/antelopev2/scrfd_10g_bnkps.onnx).
Download it to `models/laion_face/` on the project's model storage (outside the
generated dataset). In this checkout, `models` links to
`/mnt/personal/galieraf/t2i-realism/models`:

```bash
mkdir -p models/laion_face
curl -fL \
  https://huggingface.co/ByteDance/InfiniteYou/resolve/main/supports/insightface/models/antelopev2/scrfd_10g_bnkps.onnx \
  -o models/laion_face/scrfd_10g_bnkps.onnx
```

The model page lists SHA256
`5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91`.
The downloader records the hash of the supplied weights in its settings.

After metadata preparation finishes, run:

```bash
python scripts/prepare_laion_face.py download \
  --output-dir data/laion_face --count 500 \
  --face-model models/laion_face/scrfd_10g_bnkps.onnx \
  --face-threshold 0.5
```

Images must first pass decoding and resolution checks, then have at least one
detected face. Full images are saved; faces are not cropped. Detection runs in
candidate order after parallel downloads, using only the SCRFD detector.
`--face-device cpu` is the default; `--face-device cuda` selects GPU inference.
Image decoding/preparation errors (including OpenCV dimension errors) produce a
`face_processing_error` rejection and processing continues. Runtime failures,
such as CUDA/ONNX execution errors, stop the run and leave the affected candidate
available for a retry. Zero detections produce a `no_face_detected` rejection record.

Accepted records contain `face_count`, `max_face_area_ratio`, and `faces`. Each
face has `bbox_xyxy`, `bbox_normalized`, `confidence`, and `area_ratio`, plus
landmarks if the supplied model produces them. Pixel coordinates refer to the
saved image after EXIF orientation correction. Boxes are clipped to image bounds;
`area_ratio = (x2 - x1) * (y2 - y1) / (width * height)`. This measures the bounding
rectangle, rather than a segmentation of the face itself. `faces` is a JSON array
in `metadata.jsonl` and a JSON-encoded CSV cell in `metadata.csv`.

There is no automatic face-size filter yet. For later filtering, a condition like
`max_face_area_ratio >= 0.05` means at least one face box covers 5% of the image.
Choose the threshold after inspecting the pilot. `--face-threshold` controls
detection confidence, not face size. `--face-input-size` defaults to 640; fixed
input models use their native size, which is recorded in `selection_config.json`.
Model hash, package versions, and detector thresholds are recorded too.

Resume with the same detector settings. To enable detection on a directory that
already has downloads made without it, use `download --clean` or start a new
output directory. Adding detection does not require rerunning candidate
preparation. Invalid weights or missing dependencies are checked before cleanup.

The [manual review gallery](README_laion_face_gallery.md) shows downloaded images,
original captions and face boxes, and saves `keep`/`exclude`/`later` decisions,
notes and tags in a separate SQLite database. It supports keyboard review,
status/face filters and CSV/JSONL export without changing source images or metadata.
Start it with `.venv/bin/python scripts/review_laion_face.py`.

## GPU execution on the cluster

The single detector requirements file installs ONNX Runtime GPU 1.20.2, which
supports both CPU and CUDA execution, to match the existing `.venv` PyTorch
2.5.1+cu124 / cuDNN 9.
InsightFace is pinned to 0.7.3 because newer releases require the separate CPU
`onnxruntime` distribution, which conflicts with the GPU distribution. Version
0.7.3 builds a Cython/C++ extension during installation and requires a C++ compiler;
the project's Python/GCC module provides one.
The [official compatibility table](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements)
lists ONNX Runtime 1.20.x as compatible with PyTorch >=2.4 for CUDA 12.x / cuDNN 9.
The downloader imports PyTorch before creating the CUDA session to preload its
CUDA/cuDNN libraries. For CUDA runs, the CLI first restarts itself once with the
active environment's `nvidia/*/lib` and `torch/lib` directories on `LD_LIBRARY_PATH`,
so ONNX Runtime 1.20 can also locate cuDNN's auxiliary libraries. ONNX Runtime
uses explicit single-thread CPU pools to avoid affinity errors within Slurm's
restricted CPU allocation. Installing dependencies does not require an allocated GPU;
running CUDA inference does.

```bash
module load Python/3.12.3-GCCcore-13.3.0
source .venv/bin/activate
# Only needed if the CPU ONNX Runtime package was previously installed:
python -m pip uninstall -y onnxruntime
python -m pip install -r requirements-laion-face-detector.txt
python -c 'import sys; print(sys.executable)'
```

Do not install both `onnxruntime` and `onnxruntime-gpu` in the same environment:
they provide the same Python module. Use the same environment when installing
dependencies and running the download command. Other environments may need a
different ONNX Runtime version matched to their CUDA/cuDNN libraries.

Interactive jobs on this cluster are allowed only in `*fast` partitions. Request
one GPU in `gpufast`:

```bash
srun --partition=gpufast --gres=gpu:1 --cpus-per-task=4 \
  --mem=16G --time=02:00:00 --pty bash
```

Inside the allocated shell, return to the project root, load the Python module
and activate the same environment again:

```bash
cd /home/galieraf/projects/t2i-realism
module load Python/3.12.3-GCCcore-13.3.0
source .venv/bin/activate
nvidia-smi
python scripts/prepare_laion_face.py download \
  --output-dir data/laion_face --count 500 --workers 8 \
  --face-model models/laion_face/scrfd_10g_bnkps.onnx \
  --face-device cuda --face-threshold 0.5
```

This assumes the ONNX model has already been downloaded and candidate preparation
has finished. CUDA initialization checks for an available GPU and an active CUDA
provider, then runs a warm-up inference before any explicit cleanup. Failure stops
the command instead of silently running the detector on CPU. ONNX Runtime may
still place auxiliary operations on CPU; the CUDA provider must remain active.
Startup prints the selected provider and records it in `selection_config.json`.
Use the same device when resuming a run. GPU inference can shorten detection time;
URL latency, decoding, and disk writes may still dominate total collection time.

After an interrupted download, rerun the same command without `--clean`. Already
accepted images remain in place and count toward `--count`. To keep terminal
output as well:

```bash
mkdir -p logs
set -o pipefail
python scripts/prepare_laion_face.py download \
  --output-dir data/laion_face --count 5000 --workers 8 \
  --face-model models/laion_face/scrfd_10g_bnkps.onnx \
  --face-device cuda --face-threshold 0.5 \
  2>&1 | tee -a logs/laion_face_download.log
```

Fatal Python exceptions also save a traceback to `run_error.json` in the output
directory. A Slurm timeout or operating-system kill cannot be captured this way;
check the Slurm job state in that case. Image rejections are in `failures.jsonl`.
