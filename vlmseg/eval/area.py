"""Area-based (pixel-level) agreement, insensitive to how a class is split into instances.

DAD annotates, e.g., whole text columns as a single core_text region, whereas the tools
return one box per paragraph. Instance matching counts such differences as split or merge
errors; the area-based measures compare instead the union of the boxes of each class.
For every page and class we compute |P ∩ G|, |P|, and |G| on masks at reduced resolution,
excluding the pixels of ignore areas from the predictions.
"""
from __future__ import annotations

import math

import numpy as np

from .matching import PreparedPage, match_at, resolve_pred_classes


def _paint(mask: np.ndarray, boxes: np.ndarray, s: float) -> None:
    h, w = mask.shape
    for x1, y1, x2, y2 in boxes:
        c1, r1 = max(0, int(math.floor(x1 * s))), max(0, int(math.floor(y1 * s)))
        c2, r2 = min(w, int(math.ceil(x2 * s))), min(h, int(math.ceil(y2 * s)))
        if c2 > c1 and r2 > r1:
            mask[r1:r2, c1:c2] = True


def page_area_counts(pp: PreparedPage, n_classes: int, scale: float = 0.25) -> np.ndarray:
    """Array (C, 3) with intersection, predicted area, and ground-truth area (in mask pixels)."""
    h, w = max(1, int(math.ceil(pp.height * scale))), max(1, int(math.ceil(pp.width * scale)))
    out = np.zeros((n_classes, 3), dtype=np.int64)
    ignore = np.zeros((h, w), dtype=bool)
    _paint(ignore, pp.ignore_boxes, scale)
    pred_cls = resolve_pred_classes(pp, match_at(pp, 0.5)) if len(pp.pred_boxes) else np.zeros(0, int)
    classes = set(pp.gt_cls.tolist()) | set(pred_cls.tolist())
    for c in classes:
        g = np.zeros((h, w), dtype=bool)
        p = np.zeros((h, w), dtype=bool)
        _paint(g, pp.gt_boxes[pp.gt_cls == c], scale)
        _paint(p, pp.pred_boxes[pred_cls == c], scale)
        p &= ~ignore
        out[c] = (np.count_nonzero(g & p), np.count_nonzero(p), np.count_nonzero(g))
    return out
