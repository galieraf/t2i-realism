#!/usr/bin/env bash
#SBATCH --job-name=m3_v3_base
#SBATCH --partition=amdgpulong
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=48:00:00
#SBATCH --array=0-8%3
#SBATCH --output=logs/m3_v3_base_%A_%a.out
#SBATCH --error=logs/m3_v3_base_%A_%a.err

set -euo pipefail
cd "${M3_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
generators=(SD1.4_prompt_v3 SD3.5_prompt_v3 FLUX.2_klein_9B_prompt_v3)
aspects=(quality correspondence authenticity)
task_id="${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm array}"
if [[ ! "$task_id" =~ ^[0-8]$ ]]; then
    echo "Expected array task ID 0 through 8" >&2
    exit 1
fi
generator="${generators[$((task_id % 3))]}"
aspect="${aspects[$((task_id / 3))]}"
output_dir="outputs/image_scores_prompt_v3/m3_agiqa/base_prompt/$aspect/$generator"
echo "M3 v3: generator=$generator aspect=$aspect prompt_mode=base_prompt"
exec bash jobs/evaluation/evaluate_m3_agiqa.sbatch \
    --aspects "$aspect" --prompt-modes base_prompt --offline \
    --generators "$generator" --output-dir "$output_dir"
