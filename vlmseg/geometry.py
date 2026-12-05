"""Box geometry. Boxes are [x1, y1, x2, y2] with x1 < x2 and y1 < y2."""
from __future__ import annotations

import numpy as np


def as_array(boxes) -> np.ndarray:
    a = np.asarray(boxes, dtype=float)
    return a.reshape(-1, 4)


def area(boxes) -> np.ndarray:
    b = as_array(boxes)
    return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)


def intersection(a, b) -> np.ndarray:
    """Pairwise intersection areas, shape (len(a), len(b))."""
    a, b = as_array(a), as_array(b)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    return np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)


def iou_matrix(a, b) -> np.ndarray:
    a, b = as_array(a), as_array(b)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    inter = intersection(a, b)
    union = area(a)[:, None] + area(b)[None, :] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(union > 0, inter / union, 0.0)
    return out


def coverage_matrix(a, b) -> np.ndarray:
    """Share of the area of each box in `a` covered by each box in `b`: |a ∩ b| / |a|."""
    a, b = as_array(a), as_array(b)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    inter = intersection(a, b)
    ar = area(a)[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ar > 0, inter / ar, 0.0)


def union_box(boxes) -> list[float]:
    b = as_array(boxes)
    return [float(b[:, 0].min()), float(b[:, 1].min()), float(b[:, 2].max()), float(b[:, 3].max())]


def scale_box(box, sx: float, sy: float) -> list[float]:
    x1, y1, x2, y2 = box
    return [x1 * sx, y1 * sy, x2 * sx, y2 * sy]


def xywh_to_xyxy(x, y, w, h) -> list[float]:
    return [float(x), float(y), float(x) + float(w), float(y) + float(h)]


def is_valid_box(box, width: float, height: float, tol: float = 0.0) -> bool:
    if len(box) != 4:
        return False
    x1, y1, x2, y2 = box
    if not all(np.isfinite([x1, y1, x2, y2])):
        return False
    return (x1 < x2 and y1 < y2 and x1 >= -tol and y1 >= -tol
            and x2 <= width + tol and y2 <= height + tol)


def clip_box(box, width: float, height: float) -> list[float]:
    x1, y1, x2, y2 = box
    return [min(max(x1, 0.0), width), min(max(y1, 0.0), height),
            min(max(x2, 0.0), width), min(max(y2, 0.0), height)]
