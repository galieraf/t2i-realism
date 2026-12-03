#!/bin/bash
#SBATCH --job-name=t2i_component
#SBATCH --partition=gpulong
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=72:00:00
#SBATCH --output=logs/component_%j.out
#SBATCH --error=logs/component_%j.err

cd "$HOME/projects/t2i-realism" || exit 1

source scripts/load_env.sh

echo "Job started on node: $(hostname)"
echo "Working directory: $(pwd)"
echo "Python: $(which python3)"
echo "CUDA check:"
nvidia-smi

python3 scripts/generate_component_dataset.py

echo "Job finished"