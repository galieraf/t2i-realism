#!/bin/bash
#SBATCH --job-name=sd35_prompt_v2
#SBATCH --partition=amdgpulong
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=72:00:00
#SBATCH --output=logs/sd35_prompt_v2_%j.out
#SBATCH --error=logs/sd35_prompt_v2_%j.err

set -euo pipefail

cd "$HOME/projects/t2i-realism"
source scripts/load_env.sh

echo "Job started on node: $(hostname)"
echo "Working directory: $(pwd)"
echo "Python: $(which python3)"
nvidia-smi

python3 -u scripts/SD3.5_prompt_v2/generate_dataset.py "$@"

echo "Job finished"
