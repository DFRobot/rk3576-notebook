# -*- coding: utf-8 -*-
"""CLIP preprocess / tokenize / score (rknn_model_zoo clip demo)."""
from __future__ import annotations

import gzip
import os
import re
from functools import lru_cache
from typing import List, Sequence, Tuple

import numpy as np
from PIL import Image

IMAGE_SIZE = 224
SEQUENCE_LEN = 20
PAD_VALUE = 49407
# logit_scale from openai clip-vit-base-patch32 (zoo demo)
LOGIT_SCALE = float(np.exp(4.605170249938965))


def preprocess_image(img, size=IMAGE_SIZE) -> np.ndarray:
    """PIL/np RGB -> [1,H,W,3] uint8 center-crop/pad then resize (zoo layout)."""
    if isinstance(img, Image.Image):
        arr = np.asarray(img.convert("RGB"))
    else:
        arr = np.asarray(img)
        if arr.ndim == 3 and arr.shape[2] == 3 and arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    h, w = arr.shape[:2]
    crop = size
    if h < crop:
        padh = (crop - h) // 2
        arr = np.pad(arr, ((padh, crop - h - padh), (0, 0), (0, 0)), mode="constant")
        h = crop
    if w < crop:
        padw = (crop - w) // 2
        arr = np.pad(arr, ((0, 0), (padw, crop - w - padw), (0, 0)), mode="constant")
        w = crop
    if h > crop and w > crop:
        x0, y0 = (w - crop) // 2, (h - crop) // 2
        arr = arr[y0:y0 + crop, x0:x0 + crop]
    im = Image.fromarray(arr).resize((size, size), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)[None]


@lru_cache()
def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
         list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def _get_pairs(word):
    pairs = set()
    prev = word[0]
    for ch in word[1:]:
        pairs.add((prev, ch))
        prev = ch
    return pairs


class SimpleTokenizer:
    """OpenAI CLIP BPE tokenizer (needs datasets/clip/bpe_simple_vocab_16e6.txt.gz)."""

    def __init__(self, bpe_path: str):
        self.byte_encoder = _bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        merges = gzip.open(bpe_path).read().decode("utf-8").split("\n")
        merges = merges[1:49152 - 256 - 2 + 1]
        merges = [tuple(m.split()) for m in merges]
        vocab = list(self.byte_encoder.values())
        vocab = vocab + [v + "</w>" for v in vocab]
        for merge in merges:
            vocab.append("".join(merge))
        vocab.extend(["<|startoftext|>", "<|endoftext|>"])
        self.encoder = dict(zip(vocab, range(len(vocab))))
        self.decoder = {v: k for k, v in self.encoder.items()}
        self.bpe_ranks = dict(zip(merges, range(len(merges))))
        self.cache = {"<|startoftext|>": "<|startoftext|>",
                      "<|endoftext|>": "<|endoftext|>"}
        # stdlib re has no \p{L}; ASCII-oriented pattern is enough for demo prompts
        self.pat = re.compile(
            r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[a-zA-Z]+|[0-9]+|[^a-zA-Z0-9\s]+""",
            re.IGNORECASE,
        )

    def bpe(self, token: str) -> str:
        if token in self.cache:
            return self.cache[token]
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        pairs = _get_pairs(word)
        if not pairs:
            return token + "</w>"
        while True:
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                    new_word.extend(word[i:j])
                    i = j
                except ValueError:
                    new_word.extend(word[i:])
                    break
                if word[i] == first and i < len(word) - 1 and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = _get_pairs(word)
        out = " ".join(word)
        self.cache[token] = out
        return out

    def encode(self, text: str) -> List[int]:
        text = text.lower().strip()
        bpe_tokens = []
        for token in self.pat.findall(text):
            token = "".join(self.byte_encoder[b] for b in token.encode("utf-8"))
            bpe_tokens.extend(self.encoder[bpe_token]
                              for bpe_token in self.bpe(token).split(" "))
        return bpe_tokens

    def tokenize_batch(self, texts: Sequence[str], context_length=SEQUENCE_LEN) -> np.ndarray:
        sot = self.encoder["<|startoftext|>"]
        eot = self.encoder["<|endoftext|>"]
        out = np.full((len(texts), context_length), PAD_VALUE, dtype=np.int32)
        for i, text in enumerate(texts):
            tokens = [sot] + self.encode(text)[: context_length - 2] + [eot]
            out[i, : len(tokens)] = tokens
        return out


def default_tokenizer(bpe_path: str = "datasets/clip/bpe_simple_vocab_16e6.txt.gz") -> SimpleTokenizer:
    if not os.path.isfile(bpe_path):
        raise FileNotFoundError(
            f"CLIP BPE missing: {bpe_path}. Seed with openai CLIP bpe_simple_vocab_16e6.txt.gz")
    return SimpleTokenizer(bpe_path)


def rank_texts(image_emb: np.ndarray, text_embs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Cosine-style CLIP score (zoo: matmul * logit_scale then softmax).

    Returns (probs[T], order desc).
    """
    img = np.asarray(image_emb, dtype=np.float32).reshape(-1)
    txt = np.asarray(text_embs, dtype=np.float32)
    if txt.ndim == 1:
        txt = txt[None]
    # L2 normalize helps if model didn't
    img = img / (np.linalg.norm(img) + 1e-8)
    txt = txt / (np.linalg.norm(txt, axis=-1, keepdims=True) + 1e-8)
    logits = (txt @ img) * LOGIT_SCALE
    logits = logits - logits.max()
    probs = np.exp(logits)
    probs = probs / probs.sum()
    order = np.argsort(-probs)
    return probs, order
