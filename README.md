# rk3576-notebook

English | [中文](README_CN.md)

## About

Interactive **Jupyter** demos for the **RK3576 onboard NPU**.

- Inference uses official **rknn_toolkit_lite2** (`RKNNLite`) for `.rknn` models
- LLM / VLM demos (`08`, `11`) use **librkllmrt** for `.rkllm`
- **Notebooks / weights are not in the image** — clone this repo and fetch Release assets
- **`rknn_toolkit_lite2` is installed by this repo** (`install_deps.sh` + `wheels/`); prefer image `librknnrt` when present

Target: run notebooks on the board, pick sample media, measure NPU latency, and inspect outputs.

## Deploy this repository

On the RK3576 board:

```bash
git clone https://github.com/DFRobot/rk3576-notebook.git
cd rk3576-notebook
```

## Environment setup

One script creates `.venv`, installs `requirements.txt`, and installs the bundled **rknn_toolkit_lite2** wheel:

```bash
bash install_deps.sh
source .venv/bin/activate
```

`librknnrt` (NPU) and **`librkllmrt` (LLM/VLM)** should both be **preinstalled in the board image** (`/usr/lib`).  
On older images without `librkllmrt`:

```bash
bash install_runtime.sh           # repo runtime/ → /usr/lib (sudo)
# or: bash install_runtime.sh --user   # load from ./runtime/
```

Board Bookworm should use **Python 3.11** (wheel is cp311 aarch64).

## Download models

Weights ship via GitHub Release (see [RELEASE.md](RELEASE.md)). From the repo root:

```bash
bash download_models.sh          # core vision/audio models + Qwen3-0.6B LLM
bash download_models.sh --vlm    # also Qwen3-VL-2B (needed for 08_vlm)
```

Useful options:

| Command | What you get |
|---|---|
| `bash download_models.sh` | `models-core.tar.gz` + LLM (default demos) |
| `bash download_models.sh --vlm` | default + VLM vision / instruct |
| `bash download_models.sh --core-only` | core only |
| `bash download_models.sh --llm-only` | LLM only |
| `bash download_models.sh --vlm-only` | VLM only |

Existing non-empty files are skipped. Optional env: `RK3576_GH_REPO`, `RK3576_GH_RELEASE`.

Board memory notes: [models/MEMORY_8GB.md](models/MEMORY_8GB.md).

## How to use

1. Activate the venv: `source .venv/bin/activate`
2. Start Jupyter from the repo root:

```bash
bash start_jupyter.sh
```

3. On another PC in the same LAN, open `http://<board-ip>:8888`
4. Open a notebook (`01` … `11`), run cells top to bottom
5. Use the widgets to pick models / images / audio when available

### Notebook list

| # | File | What it does | Model |
|---|---|---|---|
| 01 | `01_classification.ipynb` | ImageNet Top-5 | MobileNetV1 |
| 02 | `02_yolo_detection.ipynb` | Object detection | YOLOv5s + YOLOv8n |
| 03 | `03_person_detection.ipynb` | Person-only boxes | YOLOv5s |
| 04 | `04_yolo_pose.ipynb` | 17-keypoint pose | YOLOv8n-Pose |
| 05 | `05_yolo_segment.ipynb` | Instance masks | YOLOv8s-Seg |
| 06 | `06_ocr.ipynb` | Detect + recognize text | PPOCR v4 |
| 07 | `07_clip.ipynb` | Image–text similarity | CLIP |
| 08 | `08_vlm.ipynb` | Vision–language Q&A | Qwen3-VL-2B |
| 09 | `09_asr.ipynb` | Speech to text | Whisper |
| 10 | `10_tts.ipynb` | English text to speech | MMS-TTS |
| 11 | `11_llm.ipynb` | On-device text LLM | Qwen3-0.6B |

Helpers such as `rknn2_helper.py`, `vision_post.py`, `rkllm_helper.py` are imported by the notebooks; you normally do not run them alone.
