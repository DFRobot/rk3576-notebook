# rk3576-notebook

[English](README.md) | 中文

## 简介

面向 **RK3576 片上 NPU** 的交互式 **Jupyter** 示例。

- `.rknn` 推理使用官方 **rknn_toolkit_lite2**（`RKNNLite`）
- LLM / VLM 示例（`08`、`11`）使用 **librkllmrt** 运行 `.rkllm`
- NPU 相关运行时由 **板端镜像预装**，用户无需再手动安装
- 大模型权重 **不进 Git**，从 GitHub Release 下载

目标：在板端跑通 Notebook，选择样例素材，查看 NPU 耗时与可视化结果。

## 部署

在 RK3576 板端（或需要存放本仓库的机器）执行：

```bash
git clone git@github.com:DFRobot/rk3576-notebook.git
cd rk3576-notebook
```

若使用 HTTPS：

```bash
git clone https://github.com/DFRobot/rk3576-notebook.git
cd rk3576-notebook
```

## 环境安装（Python 虚拟环境）

建议使用虚拟环境，避免污染系统 Python 包。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

`rknn_toolkit_lite2`、`librkllmrt` 等已随板端镜像提供，此处只需安装本仓库的 Python 依赖。

退出虚拟环境：`deactivate`。

## 模型下载

权重通过 GitHub Release 分发（详见 [RELEASE.md](RELEASE.md)）。在仓库根目录执行：

```bash
bash download_models.sh          # 视觉/语音等 core + Qwen3-0.6B LLM
bash download_models.sh --vlm    # 额外下载 Qwen3-VL-2B（跑 08_vlm 需要）
```

常用选项：

| 命令 | 内容 |
|---|---|
| `bash download_models.sh` | `models-core.tar.gz` + LLM（默认演示） |
| `bash download_models.sh --vlm` | 默认 + VLM vision / instruct |
| `bash download_models.sh --core-only` | 仅 core |
| `bash download_models.sh --llm-only` | 仅 LLM |
| `bash download_models.sh --vlm-only` | 仅 VLM |

本地已存在且非空的文件会跳过。可用环境变量：`RK3576_GH_REPO`、`RK3576_GH_RELEASE`。

板端内存说明见 [models/MEMORY_8GB.md](models/MEMORY_8GB.md)。

## 使用

1. 激活虚拟环境：`source .venv/bin/activate`
2. 在仓库根目录启动 Jupyter：

```bash
bash start_jupyter.sh
```

3. 同一局域网内用浏览器打开 `http://<板子IP>:8888`
4. 打开某个 Notebook（`01` … `11`），自上而下运行单元格
5. 有控件时选择模型 / 图片 / 音频等输入

### Notebook 一览

| # | 文件 | 能做什么 | 模型 |
|---|---|---|---|
| 01 | `01_classification.ipynb` | 图片分类 Top-5 | MobileNetV1 |
| 02 | `02_yolo_detection.ipynb` | 多目标检测画框 | YOLOv5s + YOLOv8n |
| 03 | `03_person_detection.ipynb` | 只检出「人」 | 复用 YOLOv5s |
| 04 | `04_yolo_pose.ipynb` | 人体 17 关键点 | YOLOv8n-Pose |
| 05 | `05_yolo_segment.ipynb` | 实例分割 | YOLOv8s-Seg |
| 06 | `06_ocr.ipynb` | 检测并识别文字 | PPOCR v4 |
| 07 | `07_clip.ipynb` | 图文相似度 | CLIP |
| 08 | `08_vlm.ipynb` | 图文对话 | Qwen3-VL-2B |
| 09 | `09_asr.ipynb` | 语音转文字 | Whisper |
| 10 | `10_tts.ipynb` | 英文文本转语音 | MMS-TTS |
| 11 | `11_llm.ipynb` | 端侧文本问答 | Qwen3-0.6B |

`rknn2_helper.py`、`vision_post.py`、`rkllm_helper.py` 等由 Notebook 引用，一般无需单独运行。
