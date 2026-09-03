# Stable Diffusion 1.4 prompt-v2 generation

This generator reuses the shared files created for prompt v2:

- `data/prompts/prompts_v2.json`
- `data/prompts/prompt_splits_v2.json`

It generates the same 7,000 prompts with the same `base_prompt_id + 1000` seed
rule as the SD3.5 dataset. All seven variants of one base prompt therefore use
identical initial noise. Stable Diffusion 1.4 uses its native 512 x 512
resolution, FP16 weights, 50 inference steps, and guidance scale 7.5 by default.

Submit the job from the repository root:

```bash
mkdir -p logs
sbatch scripts/SD1.4_prompt_v2/run_generation.sbatch
```

Images are written to `data/generated/SD1.4_prompt_v2/images`, and metadata is
stored in `data/generated/SD1.4_prompt_v2/metadata.csv`. Complete images and
existing metadata rows are skipped after a restart; missing or invalid images
are regenerated. Metadata made with a different seed rule is rejected to avoid
mixing incompatible results.

For a small cluster smoke test:

```bash
sbatch scripts/SD1.4_prompt_v2/run_generation.sbatch --limit-prompts 2
```
