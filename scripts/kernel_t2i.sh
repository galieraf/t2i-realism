#!/bin/bash

source /etc/profile.d/modules.sh 2>/dev/null || true
source /etc/profile 2>/dev/null || true

source "$HOME/projects/t2i-realism/scripts/load_env.sh"

exec python -m ipykernel_launcher "$@"
