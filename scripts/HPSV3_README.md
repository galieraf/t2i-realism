# HPSv3 base-prompt evaluation

Submit from the repository root using the existing HPSv3 environment and cached weights:

```bash
sbatch --partition=amdgpu --time=08:00:00 --job-name=hpsv3_v3_base \
  scripts/evaluate_hpsv3.sbatch --base-only --offline --batch-size 1 \
  --generators SD1.4_prompt_v3 SD3.5_prompt_v3 FLUX.2_klein_9B_prompt_v3 \
  --output-dir outputs/image_scores_prompt_v3/hps_v3/base_prompt
```

`--base-only` evaluates every image against its metadata `base_prompt`, including
images generated with modifiers. It skips the full-prompt pass entirely. The only
score column is `hps_base_prompt` (raw reward mu). Default model settings remain
BF16 and SDPA on A100. Without this option, the original two-pass behavior remains.

Scores, paired modifier-minus-baseline summaries and PNG/PDF plots are saved in
the specified directory. Completed batches are cached for resume with the same
command. Use a separate output directory for each protocol and only one writer.

Validate metadata and image paths without inference with `--dry-run`. To rebuild
base-only reports, pass `--base-only --rebuild-reports-only --output-dir <folder>`
to `.venv/bin/python src/evaluate_hpsv3.py`; this does not load HPSv3 or require a GPU.
