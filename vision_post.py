# -*- coding: utf-8 -*-
"""Shared pre/post-processing for the vision models (YOLO family / FastSAM).

Used by notebooks 01-05. Everything is pure numpy/PIL.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------- plotting

def setup_cjk_font():
    """Configure a CJK-capable matplotlib font (keeps default if none found)."""
    import matplotlib
    from matplotlib import font_manager
    # matplotlib registers only the first face of a .ttc (usually JP);
    # JP fonts also contain simplified-Chinese glyphs
    for f in ("Noto Sans CJK JP", "Noto Serif CJK JP",
              "Noto Sans CJK SC", "Noto Serif CJK SC",
              "WenQuanYi Zen Hei", "WenQuanYi Micro Hei"):
        try:
            font_manager.findfont(f, fallback_to_default=False)
            matplotlib.rcParams["font.sans-serif"] = [f, "DejaVu Sans"]
            break
        except Exception:  # noqa: BLE001
            continue
    matplotlib.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------- pre-processing

def letterbox(img, size=640, pad=(114, 114, 114)):
    """Aspect-preserving resize + gray padding to size x size.

    Returns (padded PIL.Image, scale, pad_x, pad_y).
    Coordinate restore: x_orig = (x_model - pad_x) / scale
    """
    w, h = img.size
    scale = min(size / w, size / h)
    nw, nh = max(round(w * scale), 1), max(round(h * scale), 1)
    resized = img.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), pad)
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    canvas.paste(resized, (pad_x, pad_y))
    return canvas, scale, pad_x, pad_y


def to_input_array(img):
    """PIL.Image -> [1,H,W,3] uint8 (NHWC; normalization is baked into the model)."""
    return np.asarray(img.convert("RGB"))[None]


# ---------------------------------------------------------------- dequant

def dequant(arr, attr):
    """Restore a float32 tensor using the tensor's quantization params.
    Non-quantized tensors are returned as float32 unchanged."""
    arr = np.asarray(arr)
    if getattr(attr, "dtype", None) == 2 and attr.qnt_info.scale != 0:  # INT8
        return (arr.astype(np.float32) - attr.qnt_info.zero_point) * attr.qnt_info.scale
    return arr.astype(np.float32)


# ---------------------------------------------------------------- NMS

def box_iou(box, boxes):
    xx1 = np.maximum(box[0], boxes[:, 0])
    yy1 = np.maximum(box[1], boxes[:, 1])
    xx2 = np.minimum(box[2], boxes[:, 2])
    yy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    a = (box[2] - box[0]) * (box[3] - box[1])
    b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = a + b - inter
    return np.where(union > 0, inter / union, 0.0)


def nms(boxes, scores, iou_thresh=0.45, classes=None):
    """NMS. Per-class when `classes` is given; returns indices sorted by score desc."""
    if classes is None:
        classes = np.zeros(len(boxes), dtype=np.int64)
    keep = []
    for c in np.unique(classes):
        idx = np.where(classes == c)[0]
        order = idx[np.argsort(scores[idx])[::-1]]
        while order.size:
            cur = order[0]
            keep.append(cur)
            if order.size == 1:
                break
            iou = box_iou(boxes[cur], boxes[order[1:]])
            order = order[1:][iou <= iou_thresh]
    keep = np.array(keep, dtype=np.int64)
    return keep[np.argsort(scores[keep])[::-1]] if keep.size else keep


def unletterbox_boxes(boxes, scale, pad_x, pad_y, orig_w, orig_h):
    """Map boxes from the model-input coordinate system back to the original image."""
    boxes = boxes.copy().astype(np.float32)
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - pad_x) / scale, 0, orig_w)
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - pad_y) / scale, 0, orig_h)
    return boxes


# ---------------------------------------------------------------- YOLO decoding

def _group_heads(outputs, output_attrs):
    """Group YOLO26 output heads by grid size: {grid_h: {channels: array[c,h,w]}}."""
    branches = {}
    for arr, attr in zip(outputs, output_attrs):
        a = dequant(arr, attr)
        if a.ndim == 4 and a.shape[0] == 1:
            a = a[0]
        c, h, w = a.shape
        branches.setdefault(h, {})[c] = a
    return branches


def _decode_boxes_ltrb(box_head):
    """YOLO26 regresses (l,t,r,b) directly (no DFL); restore to input-space xyxy [h*w,4]."""
    gh, gw = box_head.shape[1], box_head.shape[2]
    stride = 640 // gh
    row, col = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
    x1 = (-box_head[0] + col + 0.5) * stride
    y1 = (-box_head[1] + row + 0.5) * stride
    x2 = (box_head[2] + col + 0.5) * stride
    y2 = (box_head[3] + row + 0.5) * stride
    return np.stack([x1, y1, x2, y2], -1).reshape(-1, 4)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def decode_builtin_nms(output, conf_thresh=0.4):
    """YOLOv5/v6/v8: decode+NMS is built into the model; output is
    [1,K,6] = (score, class, x1, y1, x2, y2).

    Returns (boxes[K,4], classes[K], scores[K]) in model-input coordinates.
    """
    det = np.asarray(output, dtype=np.float32)
    if det.ndim == 3:
        det = det[0]
    if det.shape[0] == 6 and det.shape[1] != 6:
        det = det.T
    valid = det[:, 0] >= conf_thresh
    det = det[valid]
    if len(det) == 0:
        return np.zeros((0, 4)), np.zeros(0, np.int64), np.zeros(0)
    return det[:, 2:6], det[:, 1].astype(np.int64), det[:, 0]


# YOLOv5 anchors used by rknpu2 examples/rknn_yolov5_demo (and typical yolov5s)
_YOLOV5_ANCHORS = (
    np.array([[10, 13], [16, 30], [33, 23]], dtype=np.float32),   # stride 8
    np.array([[30, 61], [62, 45], [59, 119]], dtype=np.float32),  # stride 16
    np.array([[116, 90], [156, 198], [373, 326]], dtype=np.float32),  # stride 32
)


def _yolov5_head_to_chw(arr):
    """Normalize one head to float32 [C,H,W] (C = 3*(5+num_classes))."""
    a = np.asarray(arr)
    if a.dtype != np.float32:
        a = a.astype(np.float32)
    if a.ndim == 4 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != 3:
        raise ValueError(f"unexpected YOLO head shape: {arr.shape}")
    # NCHW vs NHWC: channel is the large one (~255)
    if a.shape[0] < a.shape[-1] and a.shape[-1] in (255, 85 * 3, 3 * 85):
        a = np.transpose(a, (2, 0, 1))
    return a


def decode_yolov5_3heads(outputs, conf_thresh=0.25, nms_thresh=0.45,
                         num_classes=80, input_size=640, anchors=None):
    """Decode classic YOLOv5 3-branch heads (host-side NMS).

    Matches rknpu2 ``rknn_yolov5_demo`` layout when lite2 returns **float**
    outputs (already dequantized): each head ``[1, 255, H, W]`` with
    ``255 = 3 * (5 + 80)``, strides 8/16/32.

    Returns (boxes[K,4] xyxy, classes[K], scores[K]) in model-input coords.
    """
    if len(outputs) < 3:
        raise ValueError(f"need 3 YOLO heads, got {len(outputs)}")
    anchors = anchors or _YOLOV5_ANCHORS
    prop = 5 + num_classes
    all_boxes, all_scores, all_classes = [], [], []

    # Sort heads by spatial size descending -> stride 8,16,32
    heads = [_yolov5_head_to_chw(o) for o in outputs[:3]]
    heads = sorted(heads, key=lambda t: t.shape[1] * t.shape[2], reverse=True)

    for head, anc in zip(heads, anchors):
        c, gh, gw = head.shape
        if c != 3 * prop:
            raise ValueError(
                f"head channels={c}, expected {3 * prop} (3 anchors x {prop})")
        stride = input_size // gh
        # [3, prop, H, W]
        head = head.reshape(3, prop, gh, gw)
        # grid
        gy, gx = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
        for a in range(3):
            # values are raw (pre-sigmoid) or already sigmoid depending on graph;
            # rknn yolov5 relu export usually still needs sigmoid on obj/cls/xy
            t = head[a]
            # heuristic: if already in (0,1) for obj, skip sigmoid
            obj = t[4]
            if obj.min() < 0.0 or obj.max() > 1.0:
                xy = 1.0 / (1.0 + np.exp(-np.clip(t[0:2], -60, 60)))
                wh = 1.0 / (1.0 + np.exp(-np.clip(t[2:4], -60, 60)))
                obj = 1.0 / (1.0 + np.exp(-np.clip(obj, -60, 60)))
                cls = 1.0 / (1.0 + np.exp(-np.clip(t[5:], -60, 60)))
            else:
                xy, wh = t[0:2], t[2:4]
                cls = t[5:]
            # yolov5 decode (same as C demo after dequant)
            box_x = (xy[0] * 2.0 - 0.5 + gx) * stride
            box_y = (xy[1] * 2.0 - 0.5 + gy) * stride
            box_w = (wh[0] * 2.0) ** 2 * anc[a, 0]
            box_h = (wh[1] * 2.0) ** 2 * anc[a, 1]
            x1 = box_x - box_w / 2.0
            y1 = box_y - box_h / 2.0
            x2 = box_x + box_w / 2.0
            y2 = box_y + box_h / 2.0
            cls_id = cls.argmax(axis=0)
            cls_sc = cls.max(axis=0)
            score = obj * cls_sc
            keep = score >= conf_thresh
            if not np.any(keep):
                continue
            boxes = np.stack([x1[keep], y1[keep], x2[keep], y2[keep]], axis=-1)
            all_boxes.append(boxes)
            all_scores.append(score[keep].reshape(-1))
            all_classes.append(cls_id[keep].reshape(-1).astype(np.int64))

    if not all_boxes:
        return np.zeros((0, 4)), np.zeros(0, np.int64), np.zeros(0)
    boxes = np.concatenate(all_boxes, axis=0)
    scores = np.concatenate(all_scores, axis=0)
    classes = np.concatenate(all_classes, axis=0)
    keep = nms(boxes, scores, nms_thresh, classes)
    return boxes[keep], classes[keep], scores[keep]


def decode_yolov8_detect(outputs, conf_thresh=0.25, nms_thresh=0.45,
                         input_size=640, num_classes=80):
    """Decode rknn_model_zoo YOLOv8 detect (9 tensors: 3×(box64, cls80, score1)).

    Matches zoo ``examples/yolov8/python/yolov8.py`` post_process (score_sum
    ignored; class score used directly). Returns (boxes, classes, scores) in
    model-input coordinates.
    """
    outs = [_as_nchw(o) for o in outputs]
    if len(outs) < 6:
        raise ValueError(f"yolov8 detect expects 6/9 heads, got {len(outs)}")

    n_branch = 3
    pair = len(outs) // n_branch
    boxes_l, scores_l, classes_l = [], [], []
    for i in range(n_branch):
        base = pair * i
        box = _yolov8_box_from_dfl(outs[base], input_size)  # [1,4,H,W]
        cls = outs[base + 1]  # [1,C,H,W]
        # zoo ignores score_sum and uses ones; keep same behaviour
        sc = np.ones((1, 1, cls.shape[2], cls.shape[3]), dtype=np.float32)

        def flat(t):
            ch = t.shape[1]
            return t.transpose(0, 2, 3, 1).reshape(-1, ch)

        boxes_l.append(flat(box))
        classes_l.append(flat(cls))
        scores_l.append(flat(sc))

    boxes = np.concatenate(boxes_l, axis=0)
    classes_conf = np.concatenate(classes_l, axis=0)
    scores = np.concatenate(scores_l, axis=0).reshape(-1)

    if classes_conf.min() < 0 or classes_conf.max() > 1.5:
        classes_conf = _sigmoid(classes_conf)
    class_max = classes_conf.max(axis=-1)
    classes = classes_conf.argmax(axis=-1).astype(np.int64)
    final = class_max * scores
    keep = final >= conf_thresh
    boxes, classes, final = boxes[keep], classes[keep], final[keep]
    if len(boxes) == 0:
        return np.zeros((0, 4)), np.zeros(0, np.int64), np.zeros(0)
    keep_i = nms(boxes, final, nms_thresh, classes)
    return boxes[keep_i], classes[keep_i], final[keep_i]


def _looks_like_yolov8_detect(outputs) -> bool:
    """True for zoo YOLOv8 detect: 6 or 9 maps with a 64-ch DFL box head."""
    if len(outputs) not in (6, 9):
        return False
    try:
        a0 = _as_nchw(outputs[0])
        a1 = _as_nchw(outputs[1])
    except Exception:
        return False
    return a0.shape[1] == 64 and a1.shape[1] in (80, 1, 84)


def decode_yolo_auto(outputs, conf_thresh=0.25, nms_thresh=0.45, num_classes=80):
    """Pick decoder by output layout: builtin-NMS / YOLOv5 / YOLOv8 / YOLO26."""
    if len(outputs) == 1:
        return decode_builtin_nms(outputs[0], conf_thresh=conf_thresh)
    if len(outputs) == 3:
        return decode_yolov5_3heads(
            outputs, conf_thresh=conf_thresh, nms_thresh=nms_thresh,
            num_classes=num_classes)
    if _looks_like_yolov8_detect(outputs):
        return decode_yolov8_detect(
            outputs, conf_thresh=conf_thresh, nms_thresh=nms_thresh,
            num_classes=num_classes)
    if len(outputs) >= 6:
        # YOLO26 raw heads need attrs for dequant; assume float already
        class _A:
            dtype = 0
            class qnt_info:
                scale = 0.0
                zero_point = 0
        attrs = [_A() for _ in outputs]
        return decode_yolo26_heads(
            outputs, attrs, conf_thresh=conf_thresh, nms_thresh=nms_thresh,
            num_classes=num_classes)
    raise ValueError(f"unsupported YOLO output count: {len(outputs)}")


def decode_yolo26_heads(outputs, output_attrs, conf_thresh=0.4, nms_thresh=0.7,
                        num_classes=80):
    """YOLO26: 6 raw heads (box + score at strides 8/16/32), decoded on the host.

    Returns (boxes[K,4], classes[K], scores[K]) in model-input coordinates.
    """
    branches = _group_heads(outputs, output_attrs)
    all_boxes, all_scores, all_classes = [], [], []
    for h in sorted(branches, reverse=True):
        pair = branches[h]
        box_head, score_head = pair[4], pair[num_classes]
        boxes = _decode_boxes_ltrb(box_head)

        prob = score_head
        if prob.min() < 0 or prob.max() > 1:  # logits -> probabilities
            prob = _sigmoid(prob)
        prob = prob.transpose(1, 2, 0).reshape(-1, num_classes)
        scores = prob.max(1)
        classes = prob.argmax(1)
        keep = scores >= conf_thresh
        all_boxes.append(boxes[keep])
        all_scores.append(scores[keep])
        all_classes.append(classes[keep])

    boxes = np.concatenate(all_boxes)
    scores = np.concatenate(all_scores)
    classes = np.concatenate(all_classes)
    keep = nms(boxes, scores, nms_thresh, classes)
    return boxes[keep], classes[keep], scores[keep]


def decode_yolo26_pose(outputs, output_attrs, conf_thresh=0.4, nms_thresh=0.7,
                       num_keypoints=17):
    """YOLO26-pose: per branch box[1,4,h,w] + score[1,1,h,w] + kpt[1,K*3,h,w].

    Returns (boxes[K,4] xyxy, scores[K], keypoints[K,17,3]) in model-input
    coordinates; keypoints[...,2] is the sigmoided keypoint confidence.
    Pose detects a single class (person).
    """
    kc = num_keypoints * 3
    branches = _group_heads(outputs, output_attrs)
    all_boxes, all_scores, all_kpts = [], [], []
    for h in sorted(branches, reverse=True):
        pair = branches[h]
        if 4 not in pair or 1 not in pair or kc not in pair:
            continue
        box_head, score_head, kpt_head = pair[4], pair[1], pair[kc]
        gh, gw = box_head.shape[1], box_head.shape[2]
        stride = 640 // gh
        row, col = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")

        boxes = _decode_boxes_ltrb(box_head)
        prob = score_head[0]
        if prob.min() < 0 or prob.max() > 1:  # logits -> probabilities
            prob = _sigmoid(prob)
        keep = prob.ravel() >= conf_thresh

        # keypoints: channels 3k/3k+1 are offsets from the grid center,
        # 3k+2 is the confidence logit
        kx = (kpt_head[0::3] + col + 0.5) * stride            # [17,h,w]
        ky = (kpt_head[1::3] + row + 0.5) * stride
        kp = _sigmoid(kpt_head[2::3])
        kpts = np.stack([kx, ky, kp], -1)                     # [17,h,w,3]
        kpts = kpts.transpose(1, 2, 0, 3).reshape(-1, num_keypoints, 3)

        all_boxes.append(boxes[keep])
        all_scores.append(prob.ravel()[keep])
        all_kpts.append(kpts[keep])

    if not all_boxes:
        return (np.zeros((0, 4)), np.zeros(0),
                np.zeros((0, num_keypoints, 3)))
    boxes = np.concatenate(all_boxes)
    scores = np.concatenate(all_scores)
    kpts = np.concatenate(all_kpts)
    keep = nms(boxes, scores, nms_thresh)
    return boxes[keep], scores[keep], kpts[keep]


def decode_yolo26_seg(outputs, output_attrs, conf_thresh=0.4, nms_thresh=0.7,
                      num_classes=80, mask_dim=32):
    """YOLO26-seg: per branch box[1,4,h,w] + score[1,80,h,w] + mask
    coefficients[1,32,h,w], plus one proto head [1,32,160,160].

    Returns (boxes[K,4], classes[K], scores[K], masks[K,160,160]) in
    model-input coordinates.
    """
    branches = _group_heads(outputs, output_attrs)
    proto = None
    for h, pair in branches.items():
        if mask_dim in pair and 4 not in pair:  # only the proto head has no box
            proto = pair[mask_dim]
    if proto is None:
        raise ValueError("mask proto head [1,32,160,160] not found")

    all_boxes, all_scores, all_classes, all_coeffs = [], [], [], []
    for h in sorted(branches, reverse=True):
        pair = branches[h]
        if 4 not in pair or num_classes not in pair or mask_dim not in pair:
            continue
        box_head, score_head, mask_head = pair[4], pair[num_classes], pair[mask_dim]

        boxes = _decode_boxes_ltrb(box_head)
        prob = score_head
        if prob.min() < 0 or prob.max() > 1:  # logits -> probabilities
            prob = _sigmoid(prob)
        prob = prob.transpose(1, 2, 0).reshape(-1, num_classes)
        scores = prob.max(1)
        classes = prob.argmax(1)
        keep = scores >= conf_thresh

        coeffs = mask_head.transpose(1, 2, 0).reshape(-1, mask_dim)
        all_boxes.append(boxes[keep])
        all_scores.append(scores[keep])
        all_classes.append(classes[keep])
        all_coeffs.append(coeffs[keep])

    if not all_boxes:
        return (np.zeros((0, 4)), np.zeros(0, np.int64), np.zeros(0),
                np.zeros((0, *proto.shape[1:])))
    boxes = np.concatenate(all_boxes)
    scores = np.concatenate(all_scores)
    classes = np.concatenate(all_classes)
    coeffs = np.concatenate(all_coeffs)
    keep = nms(boxes, scores, nms_thresh, classes)
    boxes, scores, classes, coeffs = boxes[keep], scores[keep], classes[keep], coeffs[keep]

    masks = _sigmoid(coeffs @ proto.reshape(mask_dim, -1))
    masks = masks.reshape(len(boxes), *proto.shape[1:])  # [K,160,160]
    return boxes, classes, scores, masks


def unletterbox_keypoints(kpts, scale, pad_x, pad_y):
    """Map keypoints from model-input coordinates back to the original image
    (kpts [...,3], last dim = x,y,conf)."""
    kpts = kpts.copy().astype(np.float32)
    kpts[..., 0] = (kpts[..., 0] - pad_x) / scale
    kpts[..., 1] = (kpts[..., 1] - pad_y) / scale
    return kpts


# ---------------------------------------------------------------- FastSAM decoding

def decode_fastsam(outputs, conf_thresh=0.4, nms_thresh=0.7, mask_thresh=0.5):
    """FastSAM-s post-processing.

    output0: [1,37,8400] = cx,cy,w,h,conf + 32 mask coefficients (decoded,
    input scale)
    output1: [1,32,160,160] mask prototypes
    Returns (boxes[K,4] xyxy, scores[K], masks[K,160,160] float) in
    model-input coordinates.
    """
    det = np.asarray(outputs[0], dtype=np.float32)
    if det.ndim == 3:
        det = det[0]          # [37, 8400]
    det = det.T               # [8400, 37]
    protos = np.asarray(outputs[1], dtype=np.float32)
    if protos.ndim == 4:
        protos = protos[0]    # [32, 160, 160]

    keep = det[:, 4] >= conf_thresh
    det = det[keep]
    if len(det) == 0:
        return np.zeros((0, 4)), np.zeros(0), np.zeros((0, *protos.shape[1:]))
    cx, cy, w, h = det[:, 0], det[:, 1], det[:, 2], det[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    scores = det[:, 4]
    coeffs = det[:, 5:]                                   # [K, 32]
    idx = nms(boxes, scores, nms_thresh)
    boxes, scores, coeffs = boxes[idx], scores[idx], coeffs[idx]

    masks = 1.0 / (1.0 + np.exp(-np.clip(coeffs @ protos.reshape(32, -1), -60, 60)))
    masks = masks.reshape(len(boxes), *protos.shape[1:])  # [K,160,160]
    return boxes, scores, masks


def scale_masks(masks, boxes, out_shape, scale, pad_x, pad_y, input_size=640):
    """Upscale [K,160,160] masks to input size, crop to the box, then map
    back to the original image size."""
    from cv2 import resize as cv2_resize
    k = len(masks)
    up = np.stack([cv2_resize(m, (input_size, input_size)) for m in masks]) if k else masks
    out = np.zeros((k, out_shape[0], out_shape[1]), dtype=np.float32)
    for i in range(k):
        x1, y1, x2, y2 = boxes[i]
        crop = np.zeros((input_size, input_size), dtype=np.float32)
        xi1, yi1 = int(max(x1, 0)), int(max(y1, 0))
        xi2, yi2 = int(min(x2, input_size)), int(min(y2, input_size))
        crop[yi1:yi2, xi1:xi2] = up[i][yi1:yi2, xi1:xi2]
        # strip the letterbox padding, then resize to the original image
        ox1, oy1 = pad_x, pad_y
        ox2 = input_size - (input_size - int(round(out_shape[1] * scale)) - pad_x)
        oy2 = input_size - (input_size - int(round(out_shape[0] * scale)) - pad_y)
        body = crop[oy1:oy2, ox1:ox2]
        out[i] = cv2_resize(body, (out_shape[1], out_shape[0]))
    return out


# ---------------------------------------------------------------- drawing

_PALETTE = [(255, 56, 56), (255, 157, 51), (255, 225, 52), (87, 210, 60),
            (0, 210, 210), (62, 120, 255), (168, 62, 255), (255, 62, 168)]

# COCO 17 keypoints: 0 nose, 1 left eye, 2 right eye, 3 left ear, 4 right ear,
# 5 left shoulder, 6 right shoulder, 7 left elbow, 8 right elbow, 9 left wrist,
# 10 right wrist, 11 left hip, 12 right hip, 13 left knee, 14 right knee,
# 15 left ankle, 16 right ankle
COCO_SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (0, 6),
                 (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
                 (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def draw_boxes(img, boxes, classes, scores, labels=None):
    """Draw detection boxes + labels on a PIL.Image; returns a new image."""
    img = img.copy()
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except Exception:  # noqa: BLE001
        font = ImageFont.load_default()
    for i, (box, cls, score) in enumerate(zip(boxes, classes, scores)):
        color = _PALETTE[int(cls) % len(_PALETTE)]
        x1, y1, x2, y2 = [float(v) for v in box]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        name = labels[int(cls)] if labels is not None and int(cls) < len(labels) else str(int(cls))
        text = f"{name} {score:.2f}"
        tw = draw.textlength(text, font=font)
        draw.rectangle([x1, y1 - 18, x1 + tw + 6, y1], fill=color)
        draw.text((x1 + 3, y1 - 16), text, fill=(255, 255, 255), font=font)
    return img


def draw_pose(img, boxes, scores, keypoints, kpt_thresh=0.5):
    """Draw person boxes + COCO 17-keypoint skeletons on a PIL.Image.

    Keypoints with low conf are skipped; zoo also skips (x,y)==0.
    """
    img = img.copy().convert("RGB")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except Exception:  # noqa: BLE001
        font = ImageFont.load_default()
    w, h = img.size

    def _ok(pt):
        x, y, c = float(pt[0]), float(pt[1]), float(pt[2])
        if c < kpt_thresh or (x == 0 and y == 0):
            return False
        return 0 <= x < w and 0 <= y < h

    for i, (box, score, kpts) in enumerate(zip(boxes, scores, keypoints)):
        kpts = np.asarray(kpts, dtype=np.float32)
        if kpts.ndim != 2 or kpts.shape[-1] != 3:
            raise ValueError(f"keypoints expect [17,3], got {kpts.shape}")
        # Accept [3,17] by mistake
        if kpts.shape[0] == 3 and kpts.shape[1] == 17:
            kpts = kpts.T
        color = _PALETTE[i % len(_PALETTE)]
        x1, y1, x2, y2 = [float(v) for v in box]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        text = f"person {float(score):.2f}"
        tw = draw.textlength(text, font=font)
        ty = max(y1 - 18, 0)
        draw.rectangle([x1, ty, x1 + tw + 6, ty + 18], fill=color)
        draw.text((x1 + 3, ty + 2), text, fill=(255, 255, 255), font=font)
        for a, b in COCO_SKELETON:
            if _ok(kpts[a]) and _ok(kpts[b]):
                draw.line(
                    [float(kpts[a, 0]), float(kpts[a, 1]),
                     float(kpts[b, 0]), float(kpts[b, 1])],
                    fill=color, width=3)
        for x, y, c in kpts:
            if _ok((x, y, c)):
                r = 4
                draw.ellipse([x - r, y - r, x + r, y + r],
                             fill=(255, 255, 255), outline=color, width=2)
    return img


def draw_masks(img, masks, alpha=0.45):
    """Overlay binary/probability masks as translucent colors on a PIL.Image."""
    base = np.asarray(img.convert("RGB"), dtype=np.float32)
    for i, m in enumerate(masks):
        color = np.array(_PALETTE[i % len(_PALETTE)], dtype=np.float32)
        region = m > 0.5
        base[region] = base[region] * (1 - alpha) + color * alpha
    return Image.fromarray(base.astype(np.uint8))


# ---------------------------------------------------------------- YOLOv8 pose / seg (rknn_model_zoo)

def _softmax_axis(x, axis):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(np.clip(x, -60, 60))
    return e / np.sum(e, axis=axis, keepdims=True)


def _dfl_numpy(position):
    """Distribution Focal Loss decode: [1,64,H,W] -> [1,4,H,W]."""
    n, c, h, w = position.shape
    p_num = 4
    mc = c // p_num
    y = position.reshape(n, p_num, mc, h, w)
    y = _softmax_axis(y, axis=2)
    acc = np.arange(mc, dtype=np.float32).reshape(1, 1, mc, 1, 1)
    return (y * acc).sum(axis=2)


def _yolov8_box_from_dfl(position, input_size=640):
    """position [1,64,H,W] -> xyxy [1,4,H,W] in model-input pixels."""
    grid_h, grid_w = position.shape[2:4]
    col, row = np.meshgrid(np.arange(grid_w), np.arange(grid_h))
    grid = np.stack([col, row], axis=0)[None].astype(np.float32)  # [1,2,H,W]
    stride = np.array(
        [input_size / grid_h, input_size / grid_w], dtype=np.float32
    ).reshape(1, 2, 1, 1)
    pos = _dfl_numpy(position)
    box_xy = grid + 0.5 - pos[:, 0:2]
    box_xy2 = grid + 0.5 + pos[:, 2:4]
    return np.concatenate((box_xy * stride, box_xy2 * stride), axis=1)


def _as_nchw(arr):
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 3:
        a = a[None]
    if a.ndim != 4:
        raise ValueError(f"expect 4D tensor, got {a.shape}")
    _chan = (1, 4, 32, 64, 65, 80, 81)
    n, d1, d2, d3 = a.shape
    # Already NCHW: (N,C,H,W) with H==W and C in known heads
    if d2 == d3 and d1 in _chan and d1 <= d2:
        return a
    # NHWC: (N,H,W,C) with H==W and C in known heads
    if d1 == d2 and d3 in _chan and d3 <= d1:
        return np.transpose(a, (0, 3, 1, 2))
    return a


def decode_yolov8_pose(outputs, conf_thresh=0.5, nms_thresh=0.4,
                      input_size=640, num_keypoints=17):
    """Decode rknn_model_zoo yolov8_pose outputs.

    Layout (zoo ``yolov8_pose.py``): outputs[0:3] = [1,65,H,W]
    (64 DFL + 1 score), outputs[3] = keypoints [1,17,3,8400].

    Returns (boxes[K,4], scores[K], keypoints[K,17,3]) in model-input coords.
    """
    outs = list(outputs)
    if len(outs) < 4:
        raise ValueError(f"yolov8_pose expects >=4 outputs, got {len(outs)}")

    heads = [_as_nchw(o) for o in outs[:3]]
    kpt = np.asarray(outs[3], dtype=np.float32)
    # Normalize to [17,3,N]
    if kpt.ndim == 4:
        if kpt.shape[1] == 17 and kpt.shape[2] == 3:
            kpt = kpt[0]
        elif kpt.shape[1] == 3 and kpt.shape[2] == 17:
            kpt = np.transpose(kpt[0], (1, 0, 2))
        else:
            kpt = kpt.reshape(num_keypoints, 3, -1)
    elif kpt.ndim == 3 and kpt.shape[0] == 17 and kpt.shape[1] == 3:
        pass
    else:
        kpt = kpt.reshape(num_keypoints, 3, -1)

    n_tot = kpt.shape[-1]
    all_boxes, all_scores, all_kpts = [], [], []
    for head in heads:
        feat = head  # [1,65,H,W]
        gh, gw = int(feat.shape[2]), int(feat.shape[3])
        if gh == 80:
            index, stride = 0, 8
        elif gh == 40:
            index, stride = 80 * 80, 16
        elif gh == 20:
            index, stride = 80 * 80 + 40 * 40, 32
        else:
            index, stride = 0, max(input_size // max(gh, 1), 1)

        # Match zoo: always sigmoid objectness
        score = _sigmoid(feat[0, 64]).reshape(-1)  # [H*W]
        boxes = _yolov8_box_from_dfl(feat[:, :64], input_size).reshape(4, -1).T
        keep = np.where(score >= conf_thresh)[0]
        if keep.size == 0:
            continue
        flat_idx = keep + index
        valid = flat_idx < n_tot
        keep = keep[valid]
        flat_idx = flat_idx[valid]
        if keep.size == 0:
            continue
        # kpt[:, :, i] -> [17,3]; stack to [K,17,3]
        sel = np.stack([kpt[:, :, int(i)].copy() for i in flat_idx], axis=0)
        all_boxes.append(boxes[keep])
        all_scores.append(score[keep])
        all_kpts.append(sel)

    if not all_boxes:
        return (np.zeros((0, 4)), np.zeros(0),
                np.zeros((0, num_keypoints, 3)))
    boxes = np.concatenate(all_boxes, axis=0)
    scores = np.concatenate(all_scores, axis=0)
    kpts = np.concatenate(all_kpts, axis=0)
    keep = nms(boxes, scores, nms_thresh)
    return boxes[keep], scores[keep], kpts[keep]


def decode_yolov8_seg(outputs, conf_thresh=0.25, nms_thresh=0.45,
                     input_size=640, num_classes=80, mask_dim=32):
    """Decode rknn_model_zoo yolov8_seg (13 tensors: 3×(box,cls,score,seg)+proto).

    Returns (boxes[K,4], classes[K], scores[K], masks[K,H,W] bool) at input_size.
    """
    outs = [_as_nchw(o) for o in outputs]
    if len(outs) < 4:
        raise ValueError(f"yolov8_seg expects many heads, got {len(outs)}")

    proto = outs[-1]
    if proto.shape[1] != mask_dim:
        # find proto
        for o in outs:
            if o.shape[1] == mask_dim and o.shape[2] >= 80:
                proto = o
                break

    branches = [o for o in outs if o is not proto]
    # Group into sets of 4: box(64), cls(80), score(1), seg(32) — zoo order
    # Some exports omit standalone score (use ones)
    defualt_branch = 3
    if len(branches) >= 12:
        pair = len(branches) // defualt_branch
    else:
        # fallback: try detect by channel
        pair = None

    boxes_l, scores_l, classes_l, seg_l = [], [], [], []
    if pair is not None and pair >= 4:
        for i in range(defualt_branch):
            base = pair * i
            box = _yolov8_box_from_dfl(branches[base], input_size)
            cls = branches[base + 1]
            # score head may be ones
            if pair >= 3:
                sc = branches[base + 2]
                if sc.shape[1] != 1:
                    sc = np.ones((1, 1, cls.shape[2], cls.shape[3]), np.float32)
            else:
                sc = np.ones((1, 1, cls.shape[2], cls.shape[3]), np.float32)
            seg = branches[base + 3] if pair >= 4 else branches[base + 2]

            def flat(t):
                ch = t.shape[1]
                return t.transpose(0, 2, 3, 1).reshape(-1, ch)

            boxes_l.append(flat(box))
            classes_l.append(flat(cls))
            scores_l.append(flat(sc))
            seg_l.append(flat(seg))
    else:
        raise ValueError(
            f"unsupported yolov8_seg layout: {[o.shape for o in outs]}")

    boxes = np.concatenate(boxes_l)
    classes_conf = np.concatenate(classes_l)
    scores = np.concatenate(scores_l).reshape(-1)
    seg_part = np.concatenate(seg_l)

    if classes_conf.min() < 0 or classes_conf.max() > 1:
        classes_conf = _sigmoid(classes_conf)
    class_max = classes_conf.max(axis=-1)
    classes = classes_conf.argmax(axis=-1)
    # zoo: score * class_max; if score is ones, just class_max
    final = class_max * scores
    keep = final >= conf_thresh
    boxes, classes, final, seg_part = (
        boxes[keep], classes[keep], final[keep], seg_part[keep])
    if len(boxes) == 0:
        return (np.zeros((0, 4)), np.zeros(0, np.int64), np.zeros(0),
                np.zeros((0, input_size, input_size), dtype=bool))

    order = np.argsort(-final)
    boxes, classes, final, seg_part = (
        boxes[order], classes[order], final[order], seg_part[order])
    keep_i = nms(boxes, final, nms_thresh, classes)
    boxes, classes, final, seg_part = (
        boxes[keep_i], classes[keep_i], final[keep_i], seg_part[keep_i])

    ph, pw = proto.shape[-2:]
    proto_m = proto.reshape(mask_dim, -1)
    masks = _sigmoid(seg_part @ proto_m).reshape(-1, ph, pw)
    # upsample + crop
    from cv2 import resize as cv2_resize
    up = np.stack([cv2_resize(m, (input_size, input_size)) for m in masks])
    cropped = np.zeros_like(up)
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = [int(np.clip(v, 0, input_size)) for v in b]
        cropped[i, y1:y2, x1:x2] = up[i, y1:y2, x1:x2]
    return boxes, classes.astype(np.int64), final, cropped > 0.5


def decode_pose_auto(outputs, **kw):
    """Prefer yolov8_pose layout; fall back to yolo26 pose stub."""
    outs = list(outputs)
    if len(outs) >= 4:
        try:
            return decode_yolov8_pose(outs, **kw)
        except Exception as e:
            print(f"decode_yolov8_pose failed ({e}); trying yolo26 pose fallback")
    class _A:
        dtype = 0
        class qnt_info:
            scale = 0.0
            zero_point = 0
    attrs = [_A() for _ in outs]
    return decode_yolo26_pose(outs, attrs, **kw)


def decode_seg_auto(outputs, **kw):
    """Prefer yolov8_seg; fall back to yolo26 seg stub."""
    outs = list(outputs)
    if len(outs) >= 4:
        try:
            return decode_yolov8_seg(outs, **kw)
        except Exception:
            pass
    class _A:
        dtype = 0
        class qnt_info:
            scale = 0.0
            zero_point = 0
    attrs = [_A() for _ in outs]
    return decode_yolo26_seg(outs, attrs, **kw)
