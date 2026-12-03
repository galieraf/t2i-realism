# Image generation

The experiments use the prompt sets and split manifests in [data/prompts](../data/prompts/).
Run generation commands from the repository root. The model guides cover dataset
generation and small validation runs:

- [Stable Diffusion 1.4](SD1.4_prompt_v2/README.md)
- [Stable Diffusion 3.5 Medium](SD3.5_prompt_v2/README.md)
- [FLUX.2 Klein 9B](FLUX.2_klein_9B_prompt_v2/README.md)

Each guide shows how to submit the corresponding Slurm launcher. The same
generator code is used for v2 and v3. Select the input prompt and split files
and use a distinct output directory for each run.

## Generate and evaluate a new dataset

From the repository root in a GPU allocation, run a small SD1.4 example with
the v3 prompts. The first seven prompts form one scene's baseline and six
modifier variants.

```bash
source scripts/load_env.sh
run_dir="$HOME/t2i-realism-runs/sd14-v3-smoke"
python generation/SD1.4_prompt_v2/generate_dataset.py \
  --prompts data/prompts/prompts_v3.json \
  --splits data/prompts/prompt_splits_v3.json \
  --output-dir "$run_dir/generated/SD1.4_prompt_v3" \
  --limit-prompts 7

python evaluation/evaluate_clip_correspondence.py \
  --generated-root "$run_dir/generated" \
  --generators SD1.4_prompt_v3 \
  --output-dir "$run_dir/scores/clip" \
  --base-only --dry-run
```

The generator writes `images/` and `metadata.csv` in the same dataset
directory. The evaluator's `--generators` argument selects that directory
by name. Drop `--dry-run` to score the images. For a full dataset, drop
`--limit-prompts 7` and choose a fresh run directory.
