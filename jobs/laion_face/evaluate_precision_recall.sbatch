#!/usr/bin/env bash
#SBATCH --job-name=laion_keep1k_pr
#SBATCH --partition=gpulong
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/laion_keep1k_pr_%j.out
#SBATCH --error=logs/laion_keep1k_pr_%j.err

set -euo pipefail
source "${LAION_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/experiments/laion_face/env.sh"
# Required by deterministic PyTorch CUDA matrix multiplication; evaluation uses FP32.
export CUBLAS_WORKSPACE_CONFIG=:4096:8
nvidia-smi
exec .venv/bin/python -u experiments/laion_face/evaluate_laion_face_precision_recall.py --device cuda "$@"
