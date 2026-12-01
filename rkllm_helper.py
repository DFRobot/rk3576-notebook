# -*- coding: utf-8 -*-
"""ctypes wrapper for librkllmrt **1.3.x** (board multimodal / text LLM).

Matches ``rkllm-runtime`` 1.3.0 header layout:
- ``RKLLMParam`` has no img_* fields (tags live on multimodal image/audio structs)
- ``rkllm_init(..., RKLLMCallback*)``
- DeepStack vision pack mirrors ``multimodal_model_demo`` ``image_enc.cc``
"""
from __future__ import annotations

import ctypes
import os
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np

RKLLM_RUN_NORMAL = 0
RKLLM_RUN_WAITING = 1
RKLLM_RUN_FINISH = 2
RKLLM_RUN_ERROR = 3

RKLLM_INPUT_PROMPT = 0
RKLLM_INPUT_TOKEN = 1
RKLLM_INPUT_EMBED = 2
RKLLM_INPUT_MULTIMODAL = 3

RKLLM_INFER_GENERATE = 0


class RKLLMExtendParam(ctypes.Structure):
    _fields_ = [
        ("base_domain_id", ctypes.c_int32),
        ("embed_flash", ctypes.c_int8),
        ("enabled_cpus_num", ctypes.c_int8),
        ("enabled_cpus_mask", ctypes.c_uint32),
        ("n_batch", ctypes.c_uint8),
        ("use_cross_attn", ctypes.c_int8),
        ("reserved", ctypes.c_uint8 * 104),
    ]


class RKLLMParam(ctypes.Structure):
    _fields_ = [
        ("model_path", ctypes.c_char_p),
        ("max_context_len", ctypes.c_int32),
        ("max_new_tokens", ctypes.c_int32),
        ("top_k", ctypes.c_int32),
        ("n_keep", ctypes.c_int32),
        ("top_p", ctypes.c_float),
        ("temperature", ctypes.c_float),
        ("repeat_penalty", ctypes.c_float),
        ("frequency_penalty", ctypes.c_float),
        ("presence_penalty", ctypes.c_float),
        ("mirostat", ctypes.c_int32),
        ("mirostat_tau", ctypes.c_float),
        ("mirostat_eta", ctypes.c_float),
        ("skip_special_token", ctypes.c_bool),
        ("ignore_eos_token", ctypes.c_bool),
        ("is_async", ctypes.c_bool),
        ("extend_param", RKLLMExtendParam),
    ]


class RKLLMEmbedInput(ctypes.Structure):
    _fields_ = [
        ("embed", ctypes.POINTER(ctypes.c_float)),
        ("n_tokens", ctypes.c_size_t),
    ]


class RKLLMTokenInput(ctypes.Structure):
    _fields_ = [
        ("input_ids", ctypes.POINTER(ctypes.c_int32)),
        ("n_tokens", ctypes.c_size_t),
    ]


class _RKLLMImagePart(ctypes.Structure):
    _fields_ = [
        ("image_embed", ctypes.POINTER(ctypes.c_float)),
        ("n_image_tokens", ctypes.c_size_t),
        ("n_image", ctypes.c_size_t),
        ("image_start", ctypes.c_char_p),
        ("image_end", ctypes.c_char_p),
        ("image_content", ctypes.c_char_p),
        ("image_width", ctypes.c_size_t),
        ("image_height", ctypes.c_size_t),
    ]


class _RKLLMVideoPart(ctypes.Structure):
    _fields_ = [
        ("video_embed", ctypes.POINTER(ctypes.c_float)),
        ("n_frame_tokens", ctypes.c_size_t),
        ("n_frame_per_video", ctypes.c_size_t),
        ("n_video", ctypes.c_size_t),
        ("video_start", ctypes.c_char_p),
        ("video_end", ctypes.c_char_p),
        ("video_content", ctypes.c_char_p),
        ("frame_width", ctypes.c_size_t),
        ("frame_height", ctypes.c_size_t),
    ]


class _RKLLMAudioPart(ctypes.Structure):
    _fields_ = [
        ("audio_embed", ctypes.POINTER(ctypes.c_float)),
        ("n_audio_tokens", ctypes.c_size_t),
        ("n_audio", ctypes.c_size_t),
        ("audio_start", ctypes.c_char_p),
        ("audio_end", ctypes.c_char_p),
        ("audio_content", ctypes.c_char_p),
    ]


class RKLLMMultiModalInput(ctypes.Structure):
    _fields_ = [
        ("prompt", ctypes.c_char_p),
        ("image", _RKLLMImagePart),
        ("video", _RKLLMVideoPart),
        ("audio", _RKLLMAudioPart),
    ]


class _RKLLMInputUnion(ctypes.Union):
    _fields_ = [
        ("prompt_input", ctypes.c_char_p),
        ("embed_input", RKLLMEmbedInput),
        ("token_input", RKLLMTokenInput),
        ("multimodal_input", RKLLMMultiModalInput),
    ]


class RKLLMInput(ctypes.Structure):
    _anonymous_ = ("_u",)
    _fields_ = [
        ("role", ctypes.c_char_p),
        ("enable_thinking", ctypes.c_bool),
        ("input_type", ctypes.c_int),
        ("_u", _RKLLMInputUnion),
    ]


class RKLLMSamplingParam(ctypes.Structure):
    _fields_ = [
        ("top_k", ctypes.c_int32),
        ("top_p", ctypes.c_float),
        ("temperature", ctypes.c_float),
        ("repeat_penalty", ctypes.c_float),
        ("frequency_penalty", ctypes.c_float),
        ("presence_penalty", ctypes.c_float),
        ("mirostat", ctypes.c_int32),
        ("mirostat_tau", ctypes.c_float),
        ("mirostat_eta", ctypes.c_float),
    ]


class RKLLMInferParam(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_int),
        ("lora_params", ctypes.c_void_p),
        ("prompt_cache_params", ctypes.c_void_p),
        ("sampling_params", ctypes.c_void_p),
        ("keep_history", ctypes.c_int),
        ("max_new_tokens", ctypes.c_int32),
    ]


class RKLLMResultLastHiddenLayer(ctypes.Structure):
    _fields_ = [
        ("hidden_states", ctypes.POINTER(ctypes.c_float)),
        ("embd_size", ctypes.c_int),
        ("num_tokens", ctypes.c_int),
    ]


class RKLLMResultLogits(ctypes.Structure):
    _fields_ = [
        ("logits", ctypes.POINTER(ctypes.c_float)),
        ("vocab_size", ctypes.c_int),
        ("num_tokens", ctypes.c_int),
    ]


class RKLLMPerfStat(ctypes.Structure):
    _fields_ = [
        ("prefill_time_ms", ctypes.c_float),
        ("prefill_tokens", ctypes.c_int),
        ("generate_time_ms", ctypes.c_float),
        ("generate_tokens", ctypes.c_int),
        ("memory_usage_mb", ctypes.c_float),
    ]


class RKLLMResult(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_char_p),
        ("token_id", ctypes.c_int32),
        ("last_hidden_layer", RKLLMResultLastHiddenLayer),
        ("logits", RKLLMResultLogits),
        ("perf", RKLLMPerfStat),
    ]


LLMResultCallback = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.POINTER(RKLLMResult), ctypes.c_void_p, ctypes.c_int
)
LLMTokenizerCallback = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_char_p,
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_int32),
    ctypes.c_int32,
)
LLMGetEmbedCallback = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_int32),
    ctypes.c_uint64,
    ctypes.c_void_p,
    ctypes.c_uint64,
)


class RKLLMCallback(ctypes.Structure):
    _fields_ = [
        ("result_callback", LLMResultCallback),
        ("result_userdata", ctypes.c_void_p),
        ("tokenizer_callback", LLMTokenizerCallback),
        ("tokenizer_userdata", ctypes.c_void_p),
        ("embed_callback", LLMGetEmbedCallback),
        ("embed_userdata", ctypes.c_void_p),
    ]


def find_librkllmrt(candidates: Optional[Sequence[str]] = None) -> str:
    cands = list(candidates or []) + [
        "/usr/lib/librkllmrt.so",
        "runtime/librkllmrt.so",
        "tmp/rkllm_runtime/librkllmrt.so",
        os.path.join(os.path.dirname(__file__), "runtime", "librkllmrt.so"),
        os.path.join(os.path.dirname(__file__), "tmp", "rkllm_runtime", "librkllmrt.so"),
    ]
    for p in cands:
        if p and os.path.isfile(p):
            return p
    raise FileNotFoundError(
        "librkllmrt.so not found. Install via install_runtime.sh or put it under runtime/"
    )


def expand2square_rgb(arr: np.ndarray, fill: float = 127.5) -> np.ndarray:
    h, w = arr.shape[:2]
    if h == w:
        return arr
    size = max(h, w)
    out = np.full((size, size, 3), fill, dtype=arr.dtype)
    y0, x0 = (size - h) // 2, (size - w) // 2
    out[y0 : y0 + h, x0 : x0 + w] = arr
    return out


def preprocess_vlm_image(img, size: int = 448) -> np.ndarray:
    """PIL/np RGB -> [1,H,W,3] uint8 square-pad + resize (Qwen2/3-VL deploy)."""
    from PIL import Image

    if isinstance(img, Image.Image):
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    else:
        arr = np.asarray(img)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    arr = expand2square_rgb(arr, 127.5)
    im = Image.fromarray(arr).resize((size, size), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)[None]


def pack_vision_embeds(outputs: Sequence[np.ndarray]) -> Tuple[np.ndarray, int, int]:
    """Pack RKNN vision outs like multimodal_model_demo ``image_enc.cc`` DeepStack concat."""
    outs = [np.asarray(o, dtype=np.float32) for o in outputs]
    if not outs:
        raise ValueError("empty vision outputs")
    outs = [o.reshape(-1, o.shape[-1]) if o.ndim >= 2 else o.reshape(1, -1) for o in outs]
    n_tokens = outs[0].shape[0]
    embed = outs[0].shape[1]
    for o in outs:
        if o.shape[0] != n_tokens or o.shape[1] != embed:
            raise ValueError(f"mismatched vision outs: {[x.shape for x in outs]}")
    if len(outs) == 1:
        packed = outs[0].reshape(-1)
    else:
        stacked = np.stack(outs, axis=1)  # (T, N, E)
        packed = stacked.reshape(n_tokens, -1).reshape(-1)
    return np.ascontiguousarray(packed, dtype=np.float32), int(n_tokens), int(embed)


class RkllmModel:
    """Synchronous RKLLM generate helper for notebooks (runtime 1.3.x)."""

    def __init__(
        self,
        model_path: str,
        lib_path: Optional[str] = None,
        max_context_len: int = 4096,
        max_new_tokens: int = 128,
        top_k: int = 1,
        base_domain_id: int = 1,
        skip_special_token: bool = True,
    ):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(model_path)
        self.model_path = model_path
        self.lib_path = find_librkllmrt([lib_path] if lib_path else None)
        self._lib = ctypes.CDLL(self.lib_path)
        self._setup_api()
        self._texts: List[str] = []
        self._error = False
        self._cb_fn = LLMResultCallback(self._on_result)
        self._callback = RKLLMCallback()
        ctypes.memset(ctypes.byref(self._callback), 0, ctypes.sizeof(self._callback))
        self._callback.result_callback = self._cb_fn

        # Prefer library defaults then override
        self._lib.rkllm_createDefaultParam.restype = RKLLMParam
        param = self._lib.rkllm_createDefaultParam()
        self._model_path_buf = model_path.encode("utf-8")
        param.model_path = self._model_path_buf
        param.max_context_len = int(max_context_len)
        param.max_new_tokens = int(max_new_tokens)
        param.top_k = int(top_k)
        param.skip_special_token = bool(skip_special_token)
        param.is_async = False
        param.extend_param.base_domain_id = int(base_domain_id)
        if param.extend_param.n_batch < 1:
            param.extend_param.n_batch = 1

        self._handle = ctypes.c_void_p()
        ret = self._lib.rkllm_init(
            ctypes.byref(self._handle), ctypes.byref(param), ctypes.byref(self._callback)
        )
        if ret != 0:
            raise RuntimeError(f"rkllm_init failed: {ret} (lib={self.lib_path})")
        self._last_perf = None
        # Prefer built-in chat template (Qwen3-VL). Custom template disables
        # automatic parsing / thinking and can hurt multimodal quality.

    def _setup_api(self) -> None:
        lib = self._lib
        lib.rkllm_init.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(RKLLMParam),
            ctypes.POINTER(RKLLMCallback),
        ]
        lib.rkllm_init.restype = ctypes.c_int
        lib.rkllm_run.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(RKLLMInput),
            ctypes.POINTER(RKLLMInferParam),
            ctypes.c_void_p,
        ]
        lib.rkllm_run.restype = ctypes.c_int
        lib.rkllm_destroy.argtypes = [ctypes.c_void_p]
        lib.rkllm_destroy.restype = ctypes.c_int
        lib.rkllm_set_chat_template.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
        ]
        lib.rkllm_set_chat_template.restype = ctypes.c_int

    def _on_result(self, result, userdata, state):
        if state == RKLLM_RUN_ERROR:
            self._error = True
            return 0
        if result:
            # capture perf on any callback that carries it
            try:
                self._last_perf = {
                    "prefill_ms": float(result.contents.perf.prefill_time_ms),
                    "prefill_tokens": int(result.contents.perf.prefill_tokens),
                    "generate_ms": float(result.contents.perf.generate_time_ms),
                    "generate_tokens": int(result.contents.perf.generate_tokens),
                }
            except Exception:
                pass
        if state in (RKLLM_RUN_NORMAL, RKLLM_RUN_WAITING) and result:
            text = result.contents.text
            if text:
                self._texts.append(text.decode("utf-8", errors="replace"))
        return 0

    def generate_multimodal(
        self,
        prompt: str,
        image_embed: np.ndarray,
        n_image_tokens: int,
        image_width: int,
        image_height: int,
        keep_history: int = 0,
        image_placeholder: str = "<image>",
        img_start: str = "<|vision_start|>",
        img_end: str = "<|vision_end|>",
        img_content: str = "<|image_pad|>",
    ) -> Tuple[str, float]:
        if image_placeholder not in prompt:
            prompt = f"{image_placeholder}{prompt}"
        emb = np.ascontiguousarray(image_embed, dtype=np.float32).reshape(-1)
        self._texts = []
        self._error = False

        infer = RKLLMInferParam()
        ctypes.memset(ctypes.byref(infer), 0, ctypes.sizeof(infer))
        infer.mode = RKLLM_INFER_GENERATE
        infer.keep_history = int(keep_history)

        inp = RKLLMInput()
        ctypes.memset(ctypes.byref(inp), 0, ctypes.sizeof(inp))
        self._role_buf = b"user"
        self._prompt_buf = prompt.encode("utf-8")
        self._img_start_buf = img_start.encode("utf-8")
        self._img_end_buf = img_end.encode("utf-8")
        self._img_content_buf = img_content.encode("utf-8")
        inp.role = self._role_buf
        inp.enable_thinking = False
        inp.input_type = RKLLM_INPUT_MULTIMODAL
        mm = inp.multimodal_input
        mm.prompt = self._prompt_buf
        mm.image.image_embed = emb.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        mm.image.n_image_tokens = int(n_image_tokens)
        mm.image.n_image = 1
        mm.image.image_start = self._img_start_buf
        mm.image.image_end = self._img_end_buf
        mm.image.image_content = self._img_content_buf
        mm.image.image_width = int(image_width)
        mm.image.image_height = int(image_height)

        self._emb_keepalive = emb
        t0 = time.perf_counter()
        ret = self._lib.rkllm_run(self._handle, ctypes.byref(inp), ctypes.byref(infer), None)
        ms = (time.perf_counter() - t0) * 1000.0
        if ret != 0 or self._error:
            raise RuntimeError(f"rkllm_run multimodal failed: ret={ret} error={self._error}")
        return "".join(self._texts), ms

    def generate_text(self, prompt: str, keep_history: int = 0) -> Tuple[str, float]:
        self._texts = []
        self._error = False
        infer = RKLLMInferParam()
        ctypes.memset(ctypes.byref(infer), 0, ctypes.sizeof(infer))
        infer.mode = RKLLM_INFER_GENERATE
        infer.keep_history = int(keep_history)
        inp = RKLLMInput()
        ctypes.memset(ctypes.byref(inp), 0, ctypes.sizeof(inp))
        self._role_buf = b"user"
        self._prompt_buf = prompt.encode("utf-8")
        inp.role = self._role_buf
        inp.enable_thinking = False
        inp.input_type = RKLLM_INPUT_PROMPT
        inp.prompt_input = self._prompt_buf
        t0 = time.perf_counter()
        ret = self._lib.rkllm_run(self._handle, ctypes.byref(inp), ctypes.byref(infer), None)
        ms = (time.perf_counter() - t0) * 1000.0
        if ret != 0 or self._error:
            raise RuntimeError(f"rkllm_run prompt failed: ret={ret} error={self._error}")
        return "".join(self._texts), ms

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.rkllm_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
