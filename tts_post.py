# -*- coding: utf-8 -*-
"""MMS-TTS preprocess / middle / RNG helpers (rknn_model_zoo mms_tts, no torch)."""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np

MAX_LENGTH = 200
SAMPLE_RATE = 16000
HOP_LENGTH = 256  # samples per duration frame in zoo postprocess
RANDOM_NORMAL_SEED = 42

# facebook/mms-tts-eng character vocab (zoo mms_tts.py)
VOCAB: Dict[str, int] = {
    " ": 19, "'": 1, "-": 14, "0": 23, "1": 15, "2": 28, "3": 11, "4": 27,
    "5": 35, "6": 36, "_": 30,
    "a": 26, "b": 24, "c": 12, "d": 5, "e": 7, "f": 20, "g": 37, "h": 6,
    "i": 18, "j": 16, "k": 0, "l": 21, "m": 17, "n": 29, "o": 22, "p": 13,
    "q": 34, "r": 25, "s": 8, "t": 33, "u": 4, "v": 32, "w": 9, "x": 31,
    "y": 3, "z": 2, "–": 10,
}


def pad_or_trim(token_id, attention_mask, max_length: int = MAX_LENGTH):
    pad_len = max_length - len(token_id)
    if pad_len <= 0:
        return token_id[:max_length], attention_mask[:max_length]
    return token_id + [0] * pad_len, attention_mask + [0] * pad_len


def preprocess_input(text: str, vocab: Dict[str, int] = None,
                     max_length: int = MAX_LENGTH) -> Tuple[np.ndarray, np.ndarray]:
    """Text -> (input_ids [1,L] int64, attention_mask [1,L] int64)."""
    vocab = VOCAB if vocab is None else vocab
    text = list(text.lower())
    input_id = []
    for token in text:
        if token not in vocab:
            continue
        input_id.append(0)
        input_id.append(int(vocab[token]))
    input_id.append(0)
    attention_mask = [1] * len(input_id)
    input_id, attention_mask = pad_or_trim(input_id, attention_mask, max_length)
    return (
        np.asarray(input_id, dtype=np.int64)[None, ...],
        np.asarray(attention_mask, dtype=np.int64)[None, ...],
    )


def generate_random_normal(shape, seed: int = RANDOM_NORMAL_SEED) -> np.ndarray:
    """Fixed-seed normal; must match zoo C++/Python LCG + Box-Muller."""
    n = int(np.prod(shape))
    state = seed & 0xFFFFFFFF
    dst = [0.0] * n
    for i in range(0, n, 2):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        u1 = state / 4294967296.0
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        u2 = state / 4294967296.0
        r = math.sqrt(-2.0 * math.log(max(u1, 1e-12)))
        dst[i] = r * math.cos(2.0 * math.pi * u2)
        if i + 1 < n:
            dst[i + 1] = r * math.sin(2.0 * math.pi * u2)
    return np.asarray(dst, dtype=np.float32).reshape(shape)


def middle_process(log_duration, input_padding_mask, max_length: int = MAX_LENGTH,
                   speaking_rate: float = 1.0):
    """Port of zoo ``middle_process`` (torch → numpy).

    Returns attn [1,1,out,in], output_padding_mask [1,1,out], predicted_lengths_max_real.
    """
    log_duration = np.asarray(log_duration, dtype=np.float32)
    input_padding_mask = np.asarray(input_padding_mask, dtype=np.float32)
    length_scale = 1.0 / float(speaking_rate)
    duration = np.ceil(np.exp(log_duration) * input_padding_mask * length_scale)
    predicted_lengths = np.maximum(duration.sum(axis=(1, 2)), 1).astype(np.int64)
    predicted_lengths_max_real = int(predicted_lengths.max())
    predicted_lengths_max = max_length * 2

    indices = np.arange(predicted_lengths_max, dtype=predicted_lengths.dtype)
    output_padding_mask = (indices[None, :] < predicted_lengths[:, None]).astype(
        input_padding_mask.dtype
    )[:, None, :]  # (B,1,out)

    # attn_mask: (B,1,out,in)
    attn_mask = input_padding_mask[:, :, None, :] * output_padding_mask[:, :, :, None]
    batch_size, _, output_length, input_length = attn_mask.shape

    cum_duration = np.cumsum(duration, axis=-1).reshape(batch_size * input_length, 1)
    indices_out = np.arange(output_length, dtype=duration.dtype)
    valid_indices = (indices_out[None, :] < cum_duration).astype(attn_mask.dtype)
    valid_indices = valid_indices.reshape(batch_size, input_length, output_length)
    # padded_indices = valid - shift_pad(valid) along input axis
    padded = np.zeros_like(valid_indices)
    padded[:, 1:, :] = valid_indices[:, :-1, :]
    padded_indices = valid_indices - padded
    # padded_indices (B,in,out) -> unsqueeze -> transpose => (B,1,out,in)
    attn = padded_indices[:, None, :, :].transpose(0, 1, 3, 2) * attn_mask

    return (
        attn.astype(np.float32),
        output_padding_mask.astype(np.float32),
        predicted_lengths_max_real,
    )


def waveform_to_pcm(waveform, predicted_lengths_max_real: int) -> np.ndarray:
    """Trim decoder output to real length * hop (zoo: * 256)."""
    w = np.asarray(waveform, dtype=np.float32).reshape(-1)
    n = int(predicted_lengths_max_real) * HOP_LENGTH
    return w[: min(n, w.shape[0])]


def save_wav(path: str, pcm: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
    # prefer soundfile, fall back to scipy / wave
    try:
        import soundfile as sf
        sf.write(path, pcm, sample_rate)
        return
    except Exception:
        pass
    from scipy.io import wavfile
    clipped = np.clip(pcm, -1.0, 1.0)
    wavfile.write(path, sample_rate, (clipped * 32767.0).astype(np.int16))
