# RK3576 8GB Memory Notes

The board has about 8GB RAM. Leave headroom for the OS, Jupyter, and NPU runtimes (roughly 4–5GB usable for inference).

From upstream `rknn-llm/benchmark.md` (RK3576, seq=128):

| Size | Example | Approx. w4a16 runtime mem | On 8GB |
|---|---|---|---|
| 0.5–0.8B | Qwen3-0.6B | ~0.4–1.1GB | **preferred** |
| 1–2B | Qwen3-VL-2B | ~0.6–2GB + vision | **OK** (shorter context) |
| ≥3B | larger VLM/LLM | heavy weights | **avoid** running together |

## Models used in this repo

| Demo | Model |
|---|---|
| 11 LLM | `models/llm/Qwen3-0.6B-rk3576-w4a16.rkllm` (Box prebuilt) |
| 08 VLM | `qwen3-vl-2b_vision_rk3576.rknn` + `qwen3-vl-2b-instruct_…rkllm` |

Install via `download_models.sh` / GitHub Release. Unused optional LLMs are not shipped in the Release.

## Runtime tips

- Load only one LLM/VLM at a time.
- Demos can use a shorter `max_context` (≤2048 is fine).
- For VLM, release the vision encoder after embedding if the demo supports staged loading.
