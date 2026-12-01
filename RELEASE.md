# Model Release Notes

Large `.rknn` / `.rkllm` weights are **not** stored in Git. They ship via GitHub Releases.

## Assets (`models_release.json`)

| Asset | Contents | Downloaded by default |
|---|---|---|
| `models-core.tar.gz` | cnn/yolo/pose/seg/ocr/clip/asr/tts + `ppocr_cjk.ttc` | yes |
| `Qwen3-0.6B-rk3576-w4a16.rkllm` | 11 LLM | yes |
| `qwen3-vl-2b_vision_rk3576.rknn` | 08 VLM vision | no (`--vlm`) |
| `qwen3-vl-2b-instruct_w4a16_g128_rk3576.rkllm` | 08 VLM LLM | no (`--vlm`) |

Each file is under 2GB; core models are packed into one tarball.

## Maintainers: build Release assets

```bash
# From the notebook workspace root (sibling of rk3576-notebook/ and internal/)
bash internal/pack_release_assets.sh
# Output: internal/dist/release/
```

Upload to a GitHub Release whose tag matches `release_tag` in `models_release.json` (default `models-v1`), including `SHA256SUMS`.

```bash
gh release create models-v1 internal/dist/release/* \
  --repo DFRobot/rk3576-notebook \
  --title "models-v1" \
  --notes "RK3576 notebook demo models"
```

## Users: install models after clone

```bash
git clone git@github.com:DFRobot/rk3576-notebook.git
cd rk3576-notebook
bash download_models.sh          # core + llm
bash download_models.sh --vlm    # also VLM for 08
bash start_jupyter.sh
```

Optional env overrides: `RK3576_GH_REPO`, `RK3576_GH_RELEASE`.
