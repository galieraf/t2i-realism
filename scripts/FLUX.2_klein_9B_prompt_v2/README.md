# FLUX.2 Klein 9B prompt-v2 generation

This generator reuses the shared prompt-v2 inputs:

- `data/prompts/prompts_v2.json`
- `data/prompts/prompt_splits_v2.json`

It generates the same 7,000 items and uses `base_prompt_id + 1000` as the seed,
so all seven variants of each base prompt start from identical noise. Defaults
match the supplied notebook and the model's reference setup: FP16 with model CPU
offload, 1024 x 1024 output, four inference steps, and guidance scale 1.0.

The model is gated on Hugging Face. Before submitting, accept its access terms
at `https://huggingface.co/black-forest-labs/FLUX.2-klein-9B` and ensure the
cluster environment is authenticated. The installed Diffusers version must
provide `Flux2KleinPipeline`.

Submit from the repository root:

```bash
mkdir -p logs
sbatch scripts/FLUX.2_klein_9B_prompt_v2/run_generation.sbatch
```

Images are written to `data/generated/FLUX.2_klein_9B_prompt_v2/images`, with
metadata in `data/generated/FLUX.2_klein_9B_prompt_v2/metadata.csv`. Complete
images and existing metadata rows are skipped after restart. Missing or invalid
images are regenerated.

For a small cluster smoke test:

```bash
sbatch scripts/FLUX.2_klein_9B_prompt_v2/run_generation.sbatch --limit-prompts 2
```

FLUX.2 Klein 9B is released under the FLUX Non-Commercial License. Follow its
license and acceptable-use requirements, including output review/filtering.
