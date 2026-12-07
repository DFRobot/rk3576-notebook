# runtime

Board-side shared libraries for notebooks that need **RKLLM** (08 / 11).

| File | Required by | Notes |
|---|---|---|
| `librkllmrt.so` | `08_vlm`, `11_llm` | **Target: preinstalled in image** (`/usr/lib`). This copy + `install_runtime.sh` is for old images / offline fallback. |
| `librknnrt.so` | vision / ASR / … | Prefer the image-bundled NPU runtime (2.5.x). Optional here. |

```bash
bash install_runtime.sh          # sudo → /usr/lib/librkllmrt.so
# or without sudo:
bash install_runtime.sh --user   # keep under ./runtime/ (helper finds it)
```

Source of this copy: rknn-llm / rkllm_model_zoo Linux aarch64 demo (`librkllmrt` 1.3.x).
