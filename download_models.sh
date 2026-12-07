#!/bin/bash
# Download all demo models from the GitHub Release.
#
# Usage:
#   bash download_models.sh
#
# Env:
#   RK3576_GH_REPO     owner/name   (default DFRobot/rk3576-notebook)
#   RK3576_GH_RELEASE  tag          (default models-v1 from models_release.json)
#   RK3576_GH_TOKEN    optional PAT
set -euo pipefail
cd "$(dirname "$0")"

python3 - <<'PY'
from nb_download import ensure_github_groups
ensure_github_groups()
PY

echo "== done =="
