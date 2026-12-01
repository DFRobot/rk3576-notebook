#!/bin/bash
# Download demo models from GitHub Release into models/ (and ppocr font).
#
# Usage:
#   bash download_models.sh              # core + llm (default demos)
#   bash download_models.sh --vlm        # core + llm + vlm
#   bash download_models.sh --all        # same as --vlm
#   bash download_models.sh --core-only
#   bash download_models.sh --llm-only
#   bash download_models.sh --vlm-only
#
# Env:
#   RK3576_GH_REPO     owner/name   (default DFRobot/rk3576-notebook)
#   RK3576_GH_RELEASE  tag          (default models-v1 from models_release.json)
#   RK3576_GH_TOKEN    optional PAT
set -euo pipefail
cd "$(dirname "$0")"

MODE=default
while [[ $# -gt 0 ]]; do
  case "$1" in
    --all|--vlm) MODE=all; shift ;;
    --core-only) MODE=core; shift ;;
    --llm-only) MODE=llm; shift ;;
    --vlm-only) MODE=vlm; shift ;;
    -h|--help)
      sed -n '2,16p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown arg: $1"
      exit 1
      ;;
  esac
done

case "$MODE" in
  default) GROUPS=(core llm) ;;
  all)     GROUPS=(core llm vlm) ;;
  core)    GROUPS=(core) ;;
  llm)     GROUPS=(llm) ;;
  vlm)     GROUPS=(vlm) ;;
esac

python3 - "${GROUPS[@]}" <<'PY'
import sys
from nb_download import ensure_github_groups
ensure_github_groups(sys.argv[1:])
PY

echo "== done =="
