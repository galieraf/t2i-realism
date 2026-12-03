#!/usr/bin/env bash
#SBATCH --job-name=laion_keep1k_prepare
#SBATCH --partition=cpulong
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/laion_keep1k_prepare_%j.out
#SBATCH --error=logs/laion_keep1k_prepare_%j.err

set -euo pipefail
source "${LAION_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/experiments/laion_face/env.sh"
exec .venv/bin/python -u experiments/laion_face/prepare_laion_face_experiment.py "$@"
