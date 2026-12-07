#!/bin/bash
# Install Python deps for rk3576-notebook, including rknn_toolkit_lite2 when
# the board image does not ship it.
#
# Usage (on the RK3576 board):
#   bash install_deps.sh              # create .venv if needed + pip install
#   bash install_deps.sh --no-venv    # use current python (already in a venv)
#
# Optional:
#   bash install_deps.sh --runtime    # also install librknnrt / librkllmrt into
#                                     # /usr/lib (needs sudo; only if missing)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

USE_VENV=1
INSTALL_RUNTIME=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-venv) USE_VENV=0; shift ;;
    --runtime) INSTALL_RUNTIME=1; shift ;;
    -h|--help)
      sed -n '2,14p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown arg: $1"
      exit 1
      ;;
  esac
done

if [[ "$USE_VENV" -eq 1 ]]; then
  if [[ ! -d .venv ]]; then
    echo "== create .venv =="
    python3 -m venv .venv
  fi
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

PY=python3
PIP=pip
echo "== python: $($PY -V) =="

# lite2 wheel is cp311 (Bookworm board). Fail early on mismatch.
PY_TAG="$($PY -c 'import sys; print(f"cp{sys.version_info.major}{sys.version_info.minor}")')"
if [[ "$PY_TAG" != "cp311" ]]; then
  echo "WARN: bundled rknn_toolkit_lite2 wheel is cp311; this interpreter is $PY_TAG."
  echo "      On RK3576 Bookworm use system python3.11 (or rebuild the venv with it)."
fi

echo "== pip install -r requirements.txt =="
$PIP install -U pip
$PIP install -r requirements.txt

shopt -s nullglob
# Wheel names look like: ...-cp311-cp311-manylinux_2_17_aarch64.manylinux2014_aarch64.whl
# (underscore before aarch64 — do not require "-aarch64")
WHEELS=(wheels/rknn_toolkit_lite2-*-"${PY_TAG}"-*aarch64*.whl)
if [[ ${#WHEELS[@]} -eq 0 ]]; then
  WHEELS=(wheels/rknn_toolkit_lite2-*aarch64*.whl)
fi
if [[ ${#WHEELS[@]} -eq 0 ]]; then
  WHEELS=(wheels/rknn_toolkit_lite2-*.whl)
fi

# lite2 runtime deps (wheel METADATA); always ensure even if rknnlite was preinstalled
echo "== pip install rknnlite deps (ruamel.yaml / psutil) =="
$PIP install 'ruamel.yaml' psutil

if $PY -c 'from rknnlite.api import RKNNLite' 2>/dev/null; then
  echo "== rknnlite already importable, skip wheel =="
elif [[ ${#WHEELS[@]} -gt 0 ]]; then
  echo "== pip install ${WHEELS[0]} =="
  # --no-deps: avoid pip trying to pull platform wheels for aarch64 from indexes
  $PIP install --force-reinstall --no-deps "${WHEELS[0]}"
else
  echo "ERROR: no wheels/rknn_toolkit_lite2-*.whl and rknnlite not importable."
  echo "       Place the official aarch64 lite2 wheel under wheels/ and re-run."
  ls -la wheels/ 2>/dev/null || echo "       (wheels/ missing)"
  exit 1
fi

echo "== verify rknnlite =="
$PY - <<'PY'
from rknnlite.api import RKNNLite
print("rknnlite OK:", RKNNLite)
PY

have_so() { ldconfig -p 2>/dev/null | grep -q "$1" || [[ -f "/usr/lib/$1" ]] || [[ -f "/usr/lib/aarch64-linux-gnu/$1" ]]; }

if have_so librknnrt.so; then
  echo "== librknnrt.so: found =="
else
  echo "WARN: librknnrt.so not found in system paths."
  echo "      Vision demos need it. Re-run with: bash install_deps.sh --runtime"
  echo "      (or install board NPU packages / copy into /usr/lib)."
fi

if have_so librkllmrt.so; then
  echo "== librkllmrt.so: found =="
else
  echo "NOTE: librkllmrt.so not found (only needed for 08_vlm / 11_llm)."
fi

if [[ "$INSTALL_RUNTIME" -eq 1 ]]; then
  if [[ ! -d runtime ]]; then
    echo "ERROR: --runtime requested but ./runtime/ missing."
    echo "       Copy librknnrt.so / librkllmrt.so into runtime/ first."
    exit 1
  fi
  echo "== install runtime/*.so -> /usr/lib (sudo) =="
  for so in runtime/librknnrt.so runtime/librkllmrt.so; do
    [[ -f "$so" ]] || continue
    sudo cp -f "$so" /usr/lib/
    echo "  installed $so"
  done
  sudo ldconfig
fi

echo "== done =="
echo "Next: bash download_models.sh && bash start_jupyter.sh"
