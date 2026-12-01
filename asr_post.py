# -*- coding: utf-8 -*-
"""Whisper feature extract + greedy decode helpers (rknn_model_zoo whisper)."""
from __future__ import annotations

import os
from typing import Dict, Tuple

import numpy as np
from scipy.io import wavfile
from scipy import signal

SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
CHUNK_LENGTH = 20
N_SAMPLES = CHUNK_LENGTH * SAMPLE_RATE
MAX_LENGTH = CHUNK_LENGTH * 100  # 2000 mel frames
N_MELS = 80

# task codes from zoo demo
TASK_FOR_EN = 50259
TASK_FOR_ZH = 50260


def load_wav(path: str) -> np.ndarray:
    sr, data = wavfile.read(path)
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    else:
        data = data.astype(np.float32)
        if data.max() > 1.5:
            data = data / 32768.0
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SAMPLE_RATE:
        new_len = int(round(len(data) * SAMPLE_RATE / sr))
        data = signal.resample(data, new_len)
    return data.astype(np.float32)


def load_mel_filters(path: str = "datasets/asr/mel_80_filters.txt") -> np.ndarray:
    return np.loadtxt(path, dtype=np.float32).reshape((80, 201))


def _hann_window_periodic(n_fft: int = N_FFT) -> np.ndarray:
    """Match ``torch.hann_window(n_fft, periodic=True)`` used by zoo whisper."""
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / n_fft)).astype(
        np.float32
    )


def log_mel_spectrogram(audio: np.ndarray, mel_filters: np.ndarray) -> np.ndarray:
    """Return [80, T] log-mel aligned with zoo ``whisper.py`` / ``torch.stft``.

    Important: do **not** zero-pad the waveform to 20s before STFT — zoo computes
    mel on the real clip (with ``center=True`` reflect pad), then pads the mel
    to ``MAX_LENGTH``. Padding audio first changes framing and breaks encoder.
    """
    if audio.ndim != 1:
        audio = audio.reshape(-1)
    audio = audio.astype(np.float32, copy=False)
    # Clip / pad waveform to at most N_SAMPLES (20s) like demo chunk length
    if audio.shape[0] > N_SAMPLES:
        audio = audio[:N_SAMPLES]

    # torch.stft(..., center=True): reflect-pad n_fft//2 on each side
    pad = N_FFT // 2
    if audio.shape[0] == 0:
        padded = np.zeros(N_FFT, dtype=np.float32)
    else:
        padded = np.pad(audio, (pad, pad), mode="reflect")

    window = _hann_window_periodic(N_FFT)
    n_frames = 1 + (len(padded) - N_FFT) // HOP_LENGTH
    if n_frames < 1:
        n_frames = 1
        padded = np.pad(padded, (0, max(0, N_FFT - len(padded))))
    stft = np.empty((N_FFT // 2 + 1, n_frames), dtype=np.complex64)
    for i in range(n_frames):
        start = i * HOP_LENGTH
        frame = padded[start : start + N_FFT] * window
        stft[:, i] = np.fft.rfft(frame)
    # drop last frame — same as ``stft[..., :-1]`` in zoo
    magnitudes = np.abs(stft[:, :-1]) ** 2
    mel = mel_filters @ magnitudes
    log_spec = np.log10(np.clip(mel, 1e-10, None))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec.astype(np.float32)


def pad_or_trim_mel(mel: np.ndarray) -> np.ndarray:
    out = np.zeros((N_MELS, MAX_LENGTH), dtype=np.float32)
    t = min(mel.shape[1], MAX_LENGTH)
    out[:, :t] = mel[:, :t]
    return out


def read_vocab(vocab_path: str) -> Dict[str, str]:
    vocab = {}
    with open(vocab_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip("\n").split(" ")
            if len(parts) < 2:
                vocab[parts[0]] = ""
            else:
                vocab[parts[0]] = parts[1]
    return vocab


def _get_char_index(c: str) -> int:
    if "A" <= c <= "Z":
        return ord(c) - ord("A")
    if "a" <= c <= "z":
        return ord(c) - ord("a") + 26
    if "0" <= c <= "9":
        return ord(c) - ord("0") + 52
    if c == "+":
        return 62
    if c == "/":
        return 63
    return 0


def base64_decode(encoded: str) -> str:
    """Decode Whisper ZH vocab string — same algorithm as zoo ``process.cc``.

    Token pieces are concatenated (including ``=`` padding). The decoder always
    advances by 4 characters; it must **not** stop at the first ``=``.
    """
    if not encoded:
        return ""
    out = bytearray()
    index = 0
    s = encoded
    n = len(s)
    while index < n:
        if s[index] == "=":
            return " "
        if index + 1 >= n:
            break
        first = (_get_char_index(s[index]) << 2) + ((_get_char_index(s[index + 1]) & 0x30) >> 4)
        out.append(first)
        if index + 2 < n and s[index + 2] != "=":
            second = ((_get_char_index(s[index + 1]) & 0x0F) << 4) + \
                     ((_get_char_index(s[index + 2]) & 0x3C) >> 2)
            out.append(second)
            if index + 3 < n and s[index + 3] != "=":
                third = ((_get_char_index(s[index + 2]) & 0x03) << 6) + _get_char_index(s[index + 3])
                out.append(third)
        index += 4
    return out.decode("utf-8", errors="replace")


def greedy_decode(decoder_infer, out_encoder, vocab: Dict[str, str],
                  task_code: int = TASK_FOR_EN, max_steps: int = 200) -> str:
    """decoder_infer(tokens_1xN int64, encoder_out) -> logits ndarray.

    Aligns with zoo whisper demo; ``max_steps`` prevents runaway loops when
    <|endoftext|> is never predicted (C++ demo uses count < 1000).
    """
    end_token = 50257
    tokens = [50258, task_code, 50359, 50363]
    timestamp_begin = 50364
    max_tokens = 12
    tokens_str = ""
    pop_id = max_tokens
    tokens = tokens * int(max_tokens / 4)
    next_token = 50258
    steps = 0

    while next_token != end_token and steps < max_steps:
        steps += 1
        logits = decoder_infer(np.asarray([tokens], dtype=np.int64), out_encoder)
        next_token = int(np.asarray(logits)[0, -1].argmax())
        tokens.append(next_token)
        if next_token == end_token:
            tokens.pop(-1)
            break
        if next_token > timestamp_begin:
            continue
        if pop_id > 4:
            pop_id -= 1
        tokens.pop(pop_id)
        tokens_str += vocab.get(str(next_token), "")

    if steps >= max_steps and next_token != end_token:
        tokens_str += f" [truncated@max_steps={max_steps}]"

    result = tokens_str.replace("\u0120", " ").replace("<|endoftext|>", "").replace("\n", "")
    if task_code == TASK_FOR_ZH:
        result = base64_decode(result)
    return result


def prepare_encoder_input(wav_path: str,
                          mel_filters_path: str = "datasets/asr/mel_80_filters.txt"
                          ) -> np.ndarray:
    audio = load_wav(wav_path)
    mel = log_mel_spectrogram(audio, load_mel_filters(mel_filters_path))
    mel = pad_or_trim_mel(mel)
    return mel[None]  # [1,80,2000]


def pick_task_and_vocab(wav_path: str) -> Tuple[int, str]:
    name = os.path.basename(wav_path).lower()
    if "zh" in name or "cn" in name:
        return TASK_FOR_ZH, "datasets/asr/vocab_zh.txt"
    return TASK_FOR_EN, "datasets/asr/vocab_en.txt"
