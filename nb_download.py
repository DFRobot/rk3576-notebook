# -*- coding: utf-8 -*-
"""Model download helper for rk3576-notebook.

Primary source: **GitHub Release** assets (see ``models_release.json``).

Env overrides:
- ``RK3576_GH_REPO``   default ``DFRobot/rk3576-notebook``
- ``RK3576_GH_RELEASE`` default tag from manifest (``models-v1``)
- ``RK3576_GH_TOKEN``   optional; raises API rate limit for private/public

Legacy HF helpers remain for compatibility but are unused by default.
"""
from __future__ import annotations

import json
import os
import shutil
import tarfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "models_release.json"

HF_USER = os.environ.get("RK3576_HF_USER", "qhddz")
SOURCES = {
    "hf": f"https://huggingface.co/{HF_USER}",
    "mirror": f"https://hf-mirror.com/{HF_USER}",
}
DEFAULT_SOURCE = "mirror"

GH_REPO = os.environ.get("RK3576_GH_REPO", "DFRobot/rk3576-notebook")


def _load_manifest() -> dict:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"missing {MANIFEST_PATH}")
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def source_picker(default: str = "github"):
    """ipywidgets dropdown: github (default) / hf-mirror / huggingface."""
    try:
        import ipywidgets as widgets
        from IPython.display import display
    except ImportError:
        print(f"ipywidgets not installed, using default source: {default}")
        return type("W", (), {"value": default})()

    labels = [
        ("GitHub Release", "github"),
        ("HF-Mirror (China)", "mirror"),
        ("Hugging Face", "hf"),
    ]
    value = default if default in ("github", "mirror", "hf") else "github"
    w = widgets.Dropdown(
        options=labels,
        value=value,
        description="Source:",
        style={"description_width": "80px"},
        layout=widgets.Layout(width="420px"),
    )
    display(w)
    print("Then run the next cell to start downloading ▼")
    return w


def _urlopen(url: str, timeout: int = 120):
    headers = {
        "User-Agent": "rk3576-notebook-download/1.0",
        "Accept": "application/octet-stream",
    }
    token = os.environ.get("RK3576_GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token and "github.com" in url:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    return urllib.request.urlopen(req, timeout=timeout)


def _download(url: str, dst: str) -> None:
    """Streaming download with retries; writes ``.part`` then renames."""
    from urllib.parse import quote

    url = quote(url, safe=":/?&=%")
    tmp = dst + ".part"
    os.makedirs(os.path.dirname(os.path.abspath(dst)) or ".", exist_ok=True)
    last_err = None
    for attempt in range(3):
        try:
            with _urlopen(url) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                done = 0
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if total:
                        print(
                            f"\r    {done/1e6:8.1f}/{total/1e6:.1f} MB "
                            f"({done * 100 // total}%)",
                            end="",
                            flush=True,
                        )
            if total and done != total:
                raise IOError(f"incomplete file: expected {total} bytes, got {done}")
            os.replace(tmp, dst)
            print()
            return
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"\n    attempt {attempt + 1} failed: {e}")
    if os.path.exists(tmp):
        os.remove(tmp)
    raise RuntimeError(f"download failed (3 retries): {url}\n{last_err}")


def _github_asset_url(repo: str, tag: str, asset_name: str) -> str:
    # browser download URL works for public releases without API
    return f"https://github.com/{repo}/releases/download/{tag}/{asset_name}"


def _file_ready(path: str) -> bool:
    return os.path.exists(path) and os.path.getsize(path) > 0


def ensure_github_groups(
    groups: Optional[Sequence[str]] = None,
    repo: Optional[str] = None,
    tag: Optional[str] = None,
    quiet: bool = False,
) -> Tuple[int, int]:
    """Download selected groups from GitHub Release into repo paths.

    groups: subset of ``core`` / ``llm`` / ``vlm``. Default = manifest defaults.
    """
    manifest = _load_manifest()
    repo = repo or GH_REPO
    tag = tag or os.environ.get("RK3576_GH_RELEASE") or manifest["release_tag"]
    all_groups = manifest["groups"]
    if groups is None:
        groups = [name for name, g in all_groups.items() if g.get("default")]
    else:
        groups = list(groups)

    n_skip = n_dl = 0
    if not quiet:
        print(f"GitHub: {repo} @ {tag}")
        print(f"groups: {', '.join(groups)}")

    for name in groups:
        if name not in all_groups:
            raise ValueError(f"unknown group {name!r}, choose from {list(all_groups)}")
        g = all_groups[name]
        if "asset" in g and "includes" in g:
            # tar bundle
            marker_paths = g["includes"]
            if all(_file_ready(p) for p in marker_paths):
                if not quiet:
                    print(f"[{name}] already present, skip {g['asset']}")
                n_skip += 1
                continue
            url = _github_asset_url(repo, tag, g["asset"])
            tmp = str(ROOT / "tmp" / "download" / g["asset"])
            if not quiet:
                print(f"[{name}] downloading {g['asset']}")
            _download(url, tmp)
            extract_to = ROOT / g.get("extract_to", ".")
            with tarfile.open(tmp, "r:gz") as tar:
                tar.extractall(extract_to)
            if not quiet:
                print(f"[{name}] extracted -> {extract_to}")
            n_dl += 1
            continue

        for item in g.get("files", []):
            local = item["path"]
            if _file_ready(local):
                if not quiet:
                    print(f"[{name}] exists {local}")
                n_skip += 1
                continue
            url = _github_asset_url(repo, tag, item["asset"])
            if not quiet:
                print(f"[{name}] downloading {item['asset']} -> {local}")
            _download(url, local)
            n_dl += 1

    if not quiet:
        print(f"done: {n_skip} skipped, {n_dl} downloaded ✔")
    return n_skip, n_dl


def ensure_files(files, source=DEFAULT_SOURCE, quiet=False):
    """Legacy HF download: files = [(repo, remote_path, local_path), ...]."""
    if source == "github":
        raise ValueError("use ensure_github_groups() for GitHub Release downloads")
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}, choose from: {list(SOURCES)}")
    base = SOURCES[source]

    missing = [
        (r, rp, lp)
        for r, rp, lp in files
        if not (os.path.exists(lp) and os.path.getsize(lp) > 0)
    ]
    n_skip = len(files) - len(missing)
    if not files:
        return 0, 0
    if not quiet:
        print(f"Source: {base}")
        print(f"{len(files)} files: {n_skip} already exist, {len(missing)} to download")
    for repo, remote, local in missing:
        url = f"{base}/{repo}/resolve/main/{remote}"
        print(f"  downloading {remote} -> {local}")
        _download(url, local)
    if not missing and not quiet:
        print("All files ready, nothing to download ✔")
    return n_skip, len(missing)


def ensure_local(paths, hint=None):
    """Require local files to exist (no download)."""
    missing = [p for p in paths if not (os.path.exists(p) and os.path.getsize(p) > 0)]
    if missing:
        msg = "Missing local files:\n  - " + "\n  - ".join(missing)
        if hint:
            msg += "\n" + hint
        raise FileNotFoundError(msg)
    print(f"{len(paths)} local files ready ✔")
    return len(paths)


def extract_tarball(tar_path, dest_dir, marker="lib"):
    """Extract demo tarball into dest_dir (skips if already extracted)."""
    if not os.path.exists(tar_path):
        print(f"tarball missing, skipped: {tar_path}")
        return
    if os.path.isdir(os.path.join(dest_dir, marker)):
        print(f"already extracted, skipped: {dest_dir}")
        return
    os.makedirs(dest_dir, exist_ok=True)
    with tarfile.open(tar_path) as t:
        t.extractall(dest_dir)
    entries = os.listdir(dest_dir)
    if (
        len(entries) == 1
        and os.path.isdir(os.path.join(dest_dir, entries[0]))
        and os.path.isdir(os.path.join(dest_dir, entries[0], marker))
    ):
        top = os.path.join(dest_dir, entries[0])
        for name in os.listdir(top):
            shutil.move(os.path.join(top, name), os.path.join(dest_dir, name))
        os.rmdir(top)
    for name in os.listdir(dest_dir):
        p = os.path.join(dest_dir, name)
        if os.path.isfile(p) and not os.path.splitext(name)[1]:
            os.chmod(p, 0o755)
    print(f"extracted {tar_path} -> {dest_dir}")
