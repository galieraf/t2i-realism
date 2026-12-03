# LAION Aesthetic V1

The CLI preserves the inference protocol in `notebooks/evaluation/evaluate_laion_aesthetic.ipynb`:
OpenAI CLIP ViT-L/14 image preprocessing and native precision, float32 L2-normalized
image embeddings, and `sa_0_4_vit_l_14_linear.pth` (768-to-1 linear head).
The output is the raw, unclipped prediction. No prompt text is passed to the model.

Submit from the repository root, using the existing `.venv` and cached weights:

```bash
sbatch --job-name=laion_v3 jobs/evaluation/evaluate_laion_aesthetic.sbatch \
  --generators SD1.4_prompt_v3 SD3.5_prompt_v3 FLUX.2_klein_9B_prompt_v3 \
  --output-dir outputs/image_scores_prompt_v3/laion_aesthetic_v1 \
  --batch-size 32
```

The default Slurm resources are one GPU in `gpu`, 32 GB RAM and 12 hours.
Weights must already exist under `models/evaluation_cache`; the CLI verifies the
CLIP checksum and never downloads weights. Use the same arguments with
`.venv/bin/python evaluation/evaluate_laion_aesthetic.py --dry-run` for validation without
inference. `--max-base-prompts 2` restricts a trial run to two complete scene groups;
use a separate output directory for trials.

Outputs include `per_image_scores.csv`, `mean_scores.csv`, `mean_deltas.csv`,
PNG/PDF distributions, paired differences and scatter plots. Scores are cached
in `scores.jsonl`, with weight hashes and inference settings in `run_config.json`.
Rerun the same command to resume after interruption; only one process may write
to an output directory at a time. Earlier experiment outputs are separate.

Rebuild plots without inference:

```bash
source scripts/load_env.sh
python evaluation/rebuild_laion_aesthetic_plots.py \
  --output-dir outputs/image_scores_prompt_v3/laion_aesthetic_v1
```
