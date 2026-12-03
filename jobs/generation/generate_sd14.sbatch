#!/bin/bash
#SBATCH --job-name=sd14_prompt_v2
#SBATCH --partition=gpulong
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/sd14_prompt_v2_%j.out
#SBATCH --error=logs/sd14_prompt_v2_%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/load_env.sh

echo "Job started on node: $(hostname)"
echo "Working directory: $(pwd)"
echo "Python: $(which python3)"
nvidia-smi

python3 -u generation/SD1.4_prompt_v2/generate_dataset.py "$@"

echo "Job finished"
