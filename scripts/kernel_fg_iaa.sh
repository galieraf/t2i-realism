#!/usr/bin/env bash
# Load the cluster Python runtime before starting the dedicated FG-IAA kernel.
# --check validates startup; --register installs/repairs the Jupyter kernel entry.
set -eo pipefail
FG_PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$FG_PROJECT_ROOT/scripts/load_env.sh" --module-only
FG_ENV_DIR="$FG_PROJECT_ROOT/.venv-fg-iaa-py312"
if [[ ! -x "$FG_ENV_DIR/bin/python" ]]; then
    echo "Missing FG-IAA environment: $FG_ENV_DIR" >&2
    exit 1
fi
source "$FG_ENV_DIR/bin/activate"
set -u

case "${1:-}" in
    --check)
        exec "$FG_ENV_DIR/bin/python" -c \
            'import sys, ipykernel; print("Python:", sys.executable); print("ipykernel:", ipykernel.__version__)'
        ;;
    --register)
        "$FG_ENV_DIR/bin/python" - "$FG_PROJECT_ROOT" <<'PY'
import json
from pathlib import Path
import sys
from ipykernel.kernelspec import install
from jupyter_core.paths import jupyter_data_dir

root = Path(sys.argv[1])
previous = Path(jupyter_data_dir()) / "kernels/fg-iaa/kernel.json"
if previous.is_file():
    backup = previous.parent.parent / "fg-iaa.kernel.json.before-launcher"
    if not backup.exists():
        backup.write_bytes(previous.read_bytes())
kernel_dir = Path(install(user=True, kernel_name="fg-iaa", display_name="Python (FG-IAA)"))
spec_path = kernel_dir / "kernel.json"
spec = json.loads(spec_path.read_text())
spec["argv"] = ["/bin/bash", str(root / "scripts/kernel_fg_iaa.sh"), "-f", "{connection_file}"]
spec_path.write_text(json.dumps(spec, indent=2) + "\n")
print(f"Registered Python (FG-IAA): {spec_path}")
PY
        ;;
    --python)
        shift
        exec "$FG_ENV_DIR/bin/python" -u "$@"
        ;;
    *)
        exec "$FG_ENV_DIR/bin/python" -m ipykernel_launcher "$@"
        ;;
esac
