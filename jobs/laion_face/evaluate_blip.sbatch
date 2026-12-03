#!/usr/bin/env bash
#SBATCH --job-name=laion_blip_eval
#SBATCH --partition=gpulong
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/laion_blip_eval_%j.out
#SBATCH --error=logs/laion_blip_eval_%j.err

set -euo pipefail
if [[ $# -lt 1 ]]; then
    echo "Usage: sbatch jobs/laion_face/evaluate_blip.sbatch {fid MODEL|precision-recall|clip} [options]" >&2
    exit 2
fi
LAION_BLIP_STAGE="$1"
shift
source "${LAION_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/experiments/laion_face/env.sh"
LAION_BLIP_REFERENCE="${LAION_BLIP_REFERENCE:-data/laion_face_keep1k_blip_base_v1}"
LAION_BLIP_NAME="$(basename "$LAION_BLIP_REFERENCE")"
LAION_BLIP_GENERATED="data/generated/$LAION_BLIP_NAME/512"
LAION_BLIP_RESULTS="outputs/$LAION_BLIP_NAME/512"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
case "$LAION_BLIP_STAGE" in
    fid)
        if [[ $# -lt 1 ]]; then
            echo "FID needs MODEL: SD1.4, SD3.5 or FLUX.2_klein_9B" >&2
            exit 2
        fi
        LAION_BLIP_MODEL="$1"
        shift
        case "$LAION_BLIP_MODEL" in
            SD1.4|SD3.5|FLUX.2_klein_9B) ;;
            *) echo "Unknown model: $LAION_BLIP_MODEL" >&2; exit 2 ;;
        esac
        exec .venv/bin/python -u experiments/laion_face/evaluate_laion_face_fid.py \
            --reference-dir "$LAION_BLIP_REFERENCE" --generated-dir "$LAION_BLIP_GENERATED/$LAION_BLIP_MODEL" \
            --output-dir "$LAION_BLIP_RESULTS/$LAION_BLIP_MODEL" "$@"
        ;;
    precision-recall)
        exec .venv/bin/python -u experiments/laion_face/evaluate_laion_face_precision_recall.py \
            --reference-dir "$LAION_BLIP_REFERENCE" --generated-root "$LAION_BLIP_GENERATED" \
            --output-dir "$LAION_BLIP_RESULTS/precision_recall" --device cuda "$@"
        ;;
    clip)
        exec .venv/bin/python -u experiments/laion_face/evaluate_laion_face_clip_distances.py \
            --reference-dir "$LAION_BLIP_REFERENCE" --output-dir "$LAION_BLIP_RESULTS/clip_distances" \
            --device cuda "$@"
        ;;
    *) echo "Unknown evaluation stage: $LAION_BLIP_STAGE" >&2; exit 2 ;;
esac
