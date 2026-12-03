#!/bin/bash

source "$(dirname -- "${BASH_SOURCE[0]}")/load_env.sh" || exit

exec python -m ipykernel_launcher "$@"
