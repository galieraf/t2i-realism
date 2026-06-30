#!/bin/bash

source /etc/profile.d/modules.sh 2>/dev/null || true
source /etc/profile 2>/dev/null || true

module purge
module load Python/3.12.3-GCCcore-13.3.0

cd "$HOME/projects/t2i-realism" || exit 1
source .venv/bin/activate

exec "$HOME/projects/t2i-realism/.venv/bin/python" -m ipykernel_launcher "$@"
