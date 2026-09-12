#!/bin/bash
#SBATCH --job-name=flux2_k9b_v2
#SBATCH --partition=amdgpulong
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --output=logs/flux2_k9b_v2_%j.out
#SBATCH --error=logs/flux2_k9b_v2_%j.err

set -euo pipefail

cd "$HOME/projects/t2i-realism"
source scripts/load_env.sh

echo "Job started on node: $(hostname)"
echo "Working directory: $(pwd)"
echo "Python: $(which python3)"
nvidia-smi

python3 -u scripts/FLUX.2_klein_9B_prompt_v2/generate_dataset.py "$@"

echo "Job finished"
