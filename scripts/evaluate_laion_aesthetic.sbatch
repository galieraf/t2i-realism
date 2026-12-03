#!/usr/bin/env bash
#SBATCH --job-name=laion_aesthetic
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/laion_aesthetic_%j.out
#SBATCH --error=logs/laion_aesthetic_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
module purge
module load Python/3.12.3-GCCcore-13.3.0
export MPLCONFIGDIR="$PWD/models/evaluation_cache/matplotlib"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
mkdir -p "$MPLCONFIGDIR"
nvidia-smi
exec .venv/bin/python -u src/evaluate_laion_aesthetic.py --device cuda "$@"
