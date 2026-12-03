#!/usr/bin/env bash
#SBATCH --job-name=laion_keep1k_sd14
#SBATCH --partition=gpulong
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/laion_keep1k_sd14_%j.out
#SBATCH --error=logs/laion_keep1k_sd14_%j.err

set -euo pipefail
source "${LAION_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/experiments/laion_face/env.sh"
nvidia-smi
exec .venv/bin/python -u experiments/laion_face/generate_laion_face.py --generator SD1.4 "$@"
