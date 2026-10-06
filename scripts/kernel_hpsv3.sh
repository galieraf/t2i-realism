#!/usr/bin/env bash
# Load the cluster Python runtime before starting the dedicated HPSv3 kernel.
# --check validates startup; --register installs/repairs the Jupyter kernel entry.
set -eo pipefail
if ! type module >/dev/null 2>&1; then
    if [[ -f /etc/profile.d/lmod.sh ]]; then
        source /etc/profile.d/lmod.sh
    else
        source /etc/profile
    fi
fi
module purge
module load Python/3.12.3-GCCcore-13.3.0
set -u

HPS_PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
HPS_ENV_DIR="$HPS_PROJECT_ROOT/.venv-hpsv3-py312"
if [[ ! -x "$HPS_ENV_DIR/bin/python" ]]; then
    echo "Missing HPSv3 environment: $HPS_ENV_DIR" >&2
    exit 1
fi
source "$HPS_ENV_DIR/bin/activate"

case "${1:-}" in
    --check)
        exec "$HPS_ENV_DIR/bin/python" -c \
            'import sys, ipykernel; print("Python:", sys.executable); print("ipykernel:", ipykernel.__version__)'
        ;;
    --register)
        "$HPS_ENV_DIR/bin/python" - "$HPS_PROJECT_ROOT" <<'PY'
import json
from pathlib import Path
import sys
from ipykernel.kernelspec import install
from jupyter_core.paths import jupyter_data_dir

root = Path(sys.argv[1])
previous = Path(jupyter_data_dir()) / "kernels/hpsv3/kernel.json"
if previous.is_file():
    backup = previous.parent.parent / "hpsv3.kernel.json.before-launcher"
    if not backup.exists():
        backup.write_bytes(previous.read_bytes())
kernel_dir = Path(install(user=True, kernel_name="hpsv3", display_name="Python (HPSv3)"))
spec_path = kernel_dir / "kernel.json"
spec = json.loads(spec_path.read_text())
spec["argv"] = ["/bin/bash", str(root / "scripts/kernel_hpsv3.sh"), "-f", "{connection_file}"]
spec_path.write_text(json.dumps(spec, indent=2) + "\n")
print(f"Registered Python (HPSv3): {spec_path}")
PY
        ;;
    --python)
        shift
        exec "$HPS_ENV_DIR/bin/python" -u "$@"
        ;;
    *)
        # Keep the GPU allocation and cache variables inherited from the Jupyter server.
        exec "$HPS_ENV_DIR/bin/python" -m ipykernel_launcher "$@"
        ;;
esac
