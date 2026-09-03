# SD3.5 prompt-v2 generation

Prepare the shared prompt and split files once from the repository root:

```bash
source scripts/load_env.sh
python3 scripts/SD3.5_prompt_v2/prepare_prompts.py
python3 scripts/split_prompts.py \
  --input data/prompts/prompts_v2.json \
  --output data/prompts/prompt_splits_v2.json \
  --group-field base_prompt_id
```

This creates 7,000 prompts from the current 1,000 base prompts: the plain base
prompt and six separate single-modifier versions. Grouped splitting keeps all
seven versions of a base prompt in the same train, validation, or test split.
The two JSON files can be reused by each model's generation job.

Create the log directory before submitting from the repository root, then start
the SD3.5 Medium job:

```bash
mkdir -p logs
sbatch scripts/SD3.5_prompt_v2/run_generation.sbatch
```

Images are written to `data/generated/SD3.5_prompt_v2/images`, and metadata is
appended to `data/generated/SD3.5_prompt_v2/metadata.csv`. Every seed is
`base_prompt_id + 1000`, so all seven variants of one base prompt use identical
initial noise. On restart, complete images and existing metadata rows are
skipped. Missing or invalid images are regenerated. Metadata made with a
different seed rule is rejected to prevent incompatible results from being
mixed silently.

For a small cluster smoke test, pass generator arguments after the sbatch path:

```bash
sbatch scripts/SD3.5_prompt_v2/run_generation.sbatch --limit-prompts 2
```
