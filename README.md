# Text-to-image realism

Thesis experiments on how prompt modifiers affect generated images. The project
includes matched image generation, automatic evaluation, component classifiers,
a LAION-Face experiment, and a human image-perception pilot.

## Project layout

| Directory | Contents |
| --- | --- |
| [`generation/`](generation/README.md) | Prompt preparation and image generation |
| [`evaluation/`](evaluation/README.md) | Evaluators, score summaries, and plots from saved scores |
| [`classifiers/`](classifiers/README.md) | Multi-label and binary prompt-component classifiers |
| [`experiments/laion_face/`](experiments/laion_face/README.md) | Photo review, frozen selection, LAION and BLIP experiments |
| [`human_study/`](human_study/online/README.md) | Survey, deployment, and analysis |
| [`notebooks/evaluation/`](notebooks/evaluation/) | Evaluation notebooks |
| [`jobs/`](jobs/) | Slurm launchers grouped by workflow |
| [`scripts/`](scripts/) | Cluster environment and Jupyter kernel launchers |
| [`archive/`](archive/README.md) | Early generators, classifiers, notebooks, and planning notes |

## Data and results

The repository includes the [prompt sets and split manifests](data/prompts/).
Generated images, model files, and saved scores are on cluster storage:

| Repository path | Cluster location |
| --- | --- |
| `data/generated/` | `/mnt/personal/galieraf/t2i-realism/data/generated/` |
| `models/` | `/mnt/personal/galieraf/t2i-realism/models/` |
| `outputs/` | `/mnt/personal/galieraf/t2i-realism/outputs/` |

These paths are symbolic links. The saved automatic scores are in
`outputs/image_scores/` and `outputs/image_scores_prompt_v3/`. To use your own
storage, give the generator an output directory there, then point the
evaluator at its parent directory with `--generated-root`.
[Example from prompts to evaluation](generation/README.md#generate-and-evaluate-a-new-dataset).

## Cluster environment and model caches

From the repository root, load the Python module and activate the main environment:

```bash
source scripts/load_env.sh
python --version
```

Use this shell for generation, training, local checks and reports. The Slurm
launchers load their own environment. HPSv3, FG-IAA and M3-AGIQA inference use
dedicated launchers. See the [evaluation guide](evaluation/README.md). To load the cluster Python module
before creating a virtual environment, use `source scripts/load_env.sh --module-only`.

Generation, BLIP, HPSv3, FG-IAA and M3-AGIQA use the standard Hugging Face Hub
cache at `$HOME/.cache/huggingface/hub`. To use another shared location, set
`HF_HUB_CACHE` before starting Python, Slurm or Jupyter. Run with `--offline`
after the required weights are available there. For gated models, authenticate
with `hf auth login` or set `HF_TOKEN_PATH` to an existing token file.

`models/evaluation_cache` holds project assets such as OpenAI CLIP checkpoints,
the LAION Aesthetic head and evaluator source checkouts. The evaluators'
`--cache-dir` option controls those project assets.

Run Slurm launchers from the repository root after creating `logs/`. The
workflow guides list the launchers and their inputs. Run the core CPU tests
from the same shell:

```bash
python -m unittest discover -s tests
```
