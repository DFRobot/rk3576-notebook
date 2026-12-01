# rk3576-notebook

English | [中文](README_CN.md)

## About

Interactive **Jupyter** demos for the **RK3576 onboard NPU**.

- Inference uses official **rknn_toolkit_lite2** (`RKNNLite`) for `.rknn` models
- LLM / VLM demos (`08`, `11`) use **librkllmrt** for `.rkllm`
- NPU runtimes are **preinstalled in the board image**; users do not install them manually
- Large model weights are **not** in Git; download them from GitHub Releases

Target: run notebooks on the board, pick sample media, measure NPU latency, and inspect outputs.

## Deploy this repository

On the RK3576 board (or any machine that will host the files):

```bash
git clone git@github.com:DFRobot/rk3576-notebook.git
cd rk3576-notebook
```

If you use HTTPS:

```bash
git clone https://github.com/DFRobot/rk3576-notebook.git
cd rk3576-notebook
```

## Environment setup (Python venv)

Use a virtual environment so board system packages stay clean.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

`rknn_toolkit_lite2` and `librkllmrt` come with the board image; only install this repo’s Python dependencies here.

Deactivate later with `deactivate`.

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
