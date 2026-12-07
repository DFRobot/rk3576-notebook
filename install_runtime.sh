#!/bin/bash
# Install RKLLM shared library for notebooks 08_vlm / 11_llm.
# Board images often ship librknnrt (NPU) but NOT librkllmrt (LLM).
#
# Usage (on the RK3576 board, from repo root):
#   bash install_runtime.sh           # copy runtime/librkllmrt.so -> /usr/lib
#   bash install_runtime.sh --user    # only ensure ./runtime/librkllmrt.so exists
#                                     # (rkllm_helper will dlopen that path)
#
# Optional env:
#   RK3576_GH_REPO / RK3576_GH_RELEASE / RK3576_GH_TOKEN — download asset if missing
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

USER_ONLY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --user) USER_ONLY=1; shift ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

mkdir -p runtime
SO_DST="$ROOT/runtime/librkllmrt.so"
ASSET_NAME="${RK3576_RKLLM_SO_ASSET:-librkllmrt.so}"

have_system_so() {
  ldconfig -p 2>/dev/null | grep -q 'librkllmrt\.so' \
    || [[ -f /usr/lib/librkllmrt.so ]] \
    || [[ -f /usr/lib/aarch64-linux-gnu/librkllmrt.so ]]
}

download_so_if_needed() {
  if [[ -f "$SO_DST" && -s "$SO_DST" ]]; then
    return 0
  fi
  echo "== runtime/librkllmrt.so missing; try GitHub Release =="
  python3 - <<'PY'
import json, os, sys, urllib.request
from pathlib import Path
root = Path(".")
manifest = root / "models_release.json"
repo = os.environ.get("RK3576_GH_REPO", "DFRobot/rk3576-notebook")
tag = os.environ.get("RK3576_GH_RELEASE")
asset = os.environ.get("RK3576_RKLLM_SO_ASSET", "librkllmrt.so")
if not tag and manifest.is_file():
    tag = json.loads(manifest.read_text()).get("release_tag", "models-v1")
tag = tag or "models-v1"
url = f"https://github.com/{repo}/releases/download/{tag}/{asset}"
dst = root / "runtime" / "librkllmrt.so"
dst.parent.mkdir(parents=True, exist_ok=True)
headers = {"User-Agent": "rk3576-notebook-runtime/1.0", "Accept": "application/octet-stream"}
token = os.environ.get("RK3576_GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
if token:
    headers["Authorization"] = f"Bearer {token}"
print("GET", url)
req = urllib.request.Request(url, headers=headers)
try:
    with urllib.request.urlopen(req, timeout=120) as r, open(dst, "wb") as f:
        while True:
            chunk = r.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
except Exception as e:
    print("download failed:", e, file=sys.stderr)
    print("Place librkllmrt.so under runtime/ manually (from rknn-llm aarch64 package).",
          file=sys.stderr)
    sys.exit(1)
print("wrote", dst, dst.stat().st_size, "bytes")
PY
}

download_so_if_needed

if [[ ! -f "$SO_DST" || ! -s "$SO_DST" ]]; then
  echo "ERROR: $SO_DST missing/empty"
  exit 1
fi
chmod a+x "$SO_DST" || true
echo "== local runtime: $SO_DST ($(wc -c < "$SO_DST") bytes) =="

if [[ "$USER_ONLY" -eq 1 ]]; then
  echo "OK (--user). Notebooks can load runtime/librkllmrt.so without sudo."
  exit 0
fi

if have_system_so; then
  echo "== system librkllmrt.so already present =="
  ldconfig -p 2>/dev/null | grep librkllmrt || ls -la /usr/lib/librkllmrt.so
  exit 0
fi

echo "== install -> /usr/lib/librkllmrt.so (sudo) =="
sudo cp -f "$SO_DST" /usr/lib/librkllmrt.so
sudo chmod 755 /usr/lib/librkllmrt.so
sudo ldconfig
ldconfig -p 2>/dev/null | grep librkllmrt || ls -la /usr/lib/librkllmrt.so
echo "== done =="
echo "Re-run 08_vlm / 11_llm environment cell."
