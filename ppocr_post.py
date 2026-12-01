# -*- coding: utf-8 -*-
"""PPOCR det/rec helpers for RK3576 notebooks (zoo PPOCR-System simplified).

Det: resize to 480x480 uint8 (norm baked in RKNN).
Rec: resize height 48, width 320, /255; CTC decode with ppocr_keys_v1.txt.
DB unclip uses cv2 dilate fallback (no pyclipper required).
"""
from __future__ import annotations

import os
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

DET_HW = (480, 480)  # h, w
REC_HW = (48, 320)


def det_preprocess(img, hw=DET_HW) -> Tuple[np.ndarray, float, float]:
    """PIL/np RGB -> [1,H,W,3] uint8 letterbox-ish resize to fixed hw.

    Returns (input, scale_x, scale_y) mapping model coords -> original.
    """
    if isinstance(img, Image.Image):
        arr = np.asarray(img.convert("RGB"))
    else:
        arr = np.asarray(img)
        if arr.shape[-1] == 3 and arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    oh, ow = arr.shape[:2]
    th, tw = hw
    resized = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_LINEAR)
    return resized[None], ow / tw, oh / th


def _unclip_box(box: np.ndarray, unclip_ratio=1.5) -> np.ndarray:
    """Expand a 4-point box roughly without pyclipper."""
    box = box.astype(np.float32)
    c = box.mean(axis=0)
    expanded = c + (box - c) * unclip_ratio
    return expanded


def order_points_clockwise(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as TL, TR, BR, BL (required by get_rotate_crop_image)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]
    return np.stack([tl, tr, br, bl], axis=0)


def db_postprocess(pred, scale_x, scale_y, thresh=0.3, box_thresh=0.5,
                   max_candidates=200, unclip_ratio=1.5) -> np.ndarray:
    """Bitmap DB head -> boxes [N,4,2] in original image pixels (TL,TR,BR,BL)."""
    p = np.asarray(pred, dtype=np.float32)
    if p.ndim == 4:
        p = p[0]
    if p.ndim == 3:
        p = p[0] if p.shape[0] <= 2 else p[:, :, 0]
    if p.min() < 0 or p.max() > 1.5:
        p = 1.0 / (1.0 + np.exp(-np.clip(p, -60, 60)))
    bitmap = (p > thresh).astype(np.uint8) * 255
    # slight dilate to connect strokes
    bitmap = cv2.dilate(bitmap, np.ones((2, 2), np.uint8), iterations=1)
    contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    h, w = p.shape[:2]
    for cnt in contours[:max_candidates]:
        if cv2.contourArea(cnt) < 9:
            continue
        rect = cv2.minAreaRect(cnt)
        box = cv2.boxPoints(rect)
        score = float(cv2.mean(p, mask=cv2.fillPoly(
            np.zeros_like(bitmap), [box.astype(np.int32)], 1))[0])
        if score < box_thresh:
            continue
        box = _unclip_box(box, unclip_ratio)
        box[:, 0] = np.clip(box[:, 0], 0, w - 1) * scale_x
        box[:, 1] = np.clip(box[:, 1], 0, h - 1) * scale_y
        boxes.append(order_points_clockwise(box))
    if not boxes:
        return np.zeros((0, 4, 2), dtype=np.float32)
    return np.stack(boxes, axis=0).astype(np.float32)


def sorted_boxes(dt_boxes: np.ndarray) -> List[np.ndarray]:
    boxes = sorted(list(dt_boxes), key=lambda x: (x[0][1], x[0][0]))
    for i in range(len(boxes) - 1):
        for j in range(i, -1, -1):
            if abs(boxes[j + 1][0][1] - boxes[j][0][1]) < 10 and \
               boxes[j + 1][0][0] < boxes[j][0][0]:
                boxes[j], boxes[j + 1] = boxes[j + 1], boxes[j]
            else:
                break
    return boxes


def get_rotate_crop_image(img: np.ndarray, points: np.ndarray) -> np.ndarray:
    assert points.shape == (4, 2)
    points = order_points_clockwise(points)
    img_crop_width = int(max(np.linalg.norm(points[0] - points[1]),
                             np.linalg.norm(points[2] - points[3])))
    img_crop_height = int(max(np.linalg.norm(points[0] - points[3]),
                              np.linalg.norm(points[1] - points[2])))
    img_crop_width = max(img_crop_width, 1)
    img_crop_height = max(img_crop_height, 1)
    pts_std = np.float32([[0, 0], [img_crop_width, 0],
                          [img_crop_width, img_crop_height], [0, img_crop_height]])
    M = cv2.getPerspectiveTransform(points.astype(np.float32), pts_std)
    dst = cv2.warpPerspective(img, M, (img_crop_width, img_crop_height),
                              borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    if dst.shape[0] * 1.0 / dst.shape[1] >= 1.5:
        dst = np.rot90(dst)
    return dst


def rec_preprocess(crop: np.ndarray, hw=REC_HW) -> np.ndarray:
    """BGR crop (cv2) -> [1,H,W,3] float32 in 0..1 (zoo RKNN rec uses /255).

    Pass OpenCV BGR arrays. If you only have RGB/PIL, convert with
    ``cv2.cvtColor(..., cv2.COLOR_RGB2BGR)`` first.
    """
    th, tw = hw
    h, w = crop.shape[:2]
    ratio = w / float(h) if h else 1.0
    resized_w = tw if np.ceil(th * ratio) > tw else max(int(np.ceil(th * ratio)), 1)
    resized = cv2.resize(crop, (resized_w, th))
    pad = np.zeros((th, tw, 3), dtype=np.float32)
    pad[:, :resized_w, :] = resized.astype(np.float32) / 255.0
    return pad[None]


class CTCLabelDecode:
    def __init__(self, character_dict_path: str, use_space_char=True):
        chars = []
        with open(character_dict_path, "r", encoding="utf-8") as f:
            for line in f:
                chars.append(line.strip("\n").strip("\r\n"))
        if use_space_char:
            chars.append(" ")
        chars = ["blank"] + chars  # CTC blank at 0
        self.character = chars

    def __call__(self, preds: np.ndarray) -> List[Tuple[str, float]]:
        preds = np.asarray(preds, dtype=np.float32)
        if preds.ndim == 3 and preds.shape[0] == 1:
            preds = preds[0]
        # [T,C] or [C,T]
        if preds.shape[0] < preds.shape[-1] and preds.shape[0] < 200:
            pass  # [T,C]
        elif preds.shape[0] > preds.shape[-1]:
            preds = preds.T
        ids = preds.argmax(axis=-1)
        probs = preds.max(axis=-1)
        chars, confs = [], []
        prev = -1
        for i, idx in enumerate(ids):
            if idx == 0 or idx == prev:
                prev = idx
                continue
            prev = idx
            if 0 <= idx < len(self.character):
                chars.append(self.character[idx])
                confs.append(float(probs[i]))
        text = "".join(chars)
        score = float(np.mean(confs)) if confs else 0.0
        return [(text, score)]


def _cjk_font(size: int = 14):
    """Load a font that has BOTH Chinese and ASCII (scores like 0.90).

    Note: DroidSansFallback is CJK-only — digits become □; do not use it alone.
    PIL default has no CJK — Chinese becomes □.
    """
    from PIL import ImageFont
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, "ppocr_cjk.ttf"),   # bundled (wqy / noto subset)
        os.path.join(here, "ppocr_cjk.ttc"),
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]
    errors = []
    for path in candidates:
        if not os.path.isfile(path):
            continue
        try:
            font = ImageFont.truetype(path, size=size, index=0)
        except TypeError:
            try:
                font = ImageFont.truetype(path, size=size)
            except Exception as e:
                errors.append(f"{path}: {e}")
                continue
        except Exception as e:
            errors.append(f"{path}: {e}")
            continue
        # require CJK + ASCII digit glyph coverage for overlay labels
        try:
            m_cjk = font.getmask("\u6c49")  # sample CJK ideograph
            m_asc = font.getmask("0")
            if m_cjk.size[0] > 1 and m_cjk.size[1] > 1 and m_asc.size[0] > 1 and m_asc.size[1] > 1:
                font.path = path  # type: ignore[attr-defined]
                return font
            errors.append(f"{path}: missing CJK or ASCII glyphs")
        except Exception as e:
            errors.append(f"{path} mask: {e}")
            continue
    raise FileNotFoundError(
        "No usable CJK+ASCII font for OCR overlay. Install fonts-wqy-zenhei "
        f"or place ppocr_cjk.ttc next to ppocr_post.py. Tried={candidates}; errors={errors}"
    )


def draw_ocr(img: Image.Image, boxes, texts) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    font = _cjk_font(15)
    for box, (text, score) in zip(boxes, texts):
        pts = [(float(x), float(y)) for x, y in box]
        draw.line(pts + [pts[0]], fill=(0, 200, 0), width=2)
        label = f"{text} {score:.2f}"
        x0 = float(pts[0][0])
        y0 = max(float(pts[0][1]) - 18, 0.0)
        # opaque backdrop so CJK strokes stay readable on busy backgrounds
        try:
            bbox = draw.textbbox((x0, y0), label, font=font)
            pad = 1
            draw.rectangle(
                [bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad],
                fill=(255, 255, 255),
            )
        except Exception:
            pass
        draw.text((x0, y0), label, fill=(220, 0, 0), font=font)
    return out


def default_keys_path() -> str:
    return "datasets/ocr/ppocr_keys_v1.txt"
