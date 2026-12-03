#!/bin/bash
#SBATCH --job-name=prompt_component_cls
#SBATCH --partition=gpulong
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=6:00:00
#SBATCH --output=logs/prompt_component_cls_%j.out
#SBATCH --error=logs/prompt_component_cls_%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/load_env.sh

echo "Job started on node: $(hostname)"
echo "Working directory: $(pwd)"
echo "Python: $(which python3)"
nvidia-smi

python3 -u classifiers/train_prompt_component_classifier.py "$@"

echo "Job finished"
