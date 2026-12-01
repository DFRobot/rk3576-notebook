#!/bin/bash
# Start Jupyter Lab from this notebook directory (board LAN use, no token).
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# Avoid ~/.jupyter old NotebookApp settings (wrong notebook_dir / port).
export JUPYTER_CONFIG_DIR="${JUPYTER_CONFIG_DIR:-$ROOT/.jupyter_runtime}"
mkdir -p "$JUPYTER_CONFIG_DIR"

EXTRA=(
  --ip=0.0.0.0
  --port=8888
  --no-browser
  --ServerApp.root_dir="$ROOT"
  --ServerApp.allow_origin='*'
  --IdentityProvider.token=''
  --ServerApp.password=''
  --LabApp.extension_manager=readonly
)
if command -v jupyter-lab >/dev/null 2>&1; then
  exec jupyter lab "${EXTRA[@]}" "$@"
fi
exec jupyter notebook "${EXTRA[@]}" "$@"
