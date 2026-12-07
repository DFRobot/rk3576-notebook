#!/bin/bash
# Start Jupyter Lab from this notebook directory (board LAN use, no token).
# Prefer the local .venv created by install_deps.sh so rknnlite is available.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

if [[ -x "$ROOT/.venv/bin/jupyter" || -x "$ROOT/.venv/bin/jupyter-lab" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/.venv/bin/activate"
elif [[ ! -d "$ROOT/.venv" ]]; then
  echo "WARN: .venv missing. Run: bash install_deps.sh" >&2
fi

# Avoid ~/.jupyter old NotebookApp settings (wrong notebook_dir / port).
export JUPYTER_CONFIG_DIR="${JUPYTER_CONFIG_DIR:-$ROOT/.jupyter_runtime}"
mkdir -p "$JUPYTER_CONFIG_DIR"

echo "python: $(command -v python3) ($(python3 -V 2>&1))"
python3 -c 'from rknnlite.api import RKNNLite; print("rknnlite: OK")' \
  || echo "WARN: rknnlite not importable in this env — re-run bash install_deps.sh" >&2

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
