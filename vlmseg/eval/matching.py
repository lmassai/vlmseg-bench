"""Page-level matching between predictions and ground truth.

Conventions (documented in the paper, Section "Matching and metrics"):

* A prediction may carry several candidate labels when the native label of a tool is
  ambiguous (e.g., MinerU "title" for both document and section titles); it can then be
  matched to a ground-truth region of any of these classes.
* Ground-truth regions of classes that the system cannot produce, and DAD regions without a
  harmonized counterpart, become *ignore areas*: predictions lying mostly inside them
  (share of their area >= ignore_overlap) are neither true nor false positives.
* At each IoU threshold tau, predictions and ground-truth regions are matched one-to-one by
  maximizing the number of compatible pairs with IoU >= tau, ties being broken by the total
  IoU (Hungarian algorithm). A matched pair is a true positive.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..geometry import area, coverage_matrix, iou_matrix
from ..schema import Page, Region


@dataclass
class PreparedPage:
    """Ground truth and predictions of one page, filtered and ready to be matched."""
    page_id: str
    doc_id: str
    width: float
    height: float
    gt_boxes: np.ndarray          # (G, 4)
    gt_cls: np.ndarray            # (G,) class indices
    pred_boxes: np.ndarray        # (P, 4)
    pred_comp: np.ndarray         # (P, C) bool: candidate classes of each prediction
    pred_scores: np.ndarray       # (P,)
    pred_rank: np.ndarray         # (P,)
    iou: np.ndarray               # (P, G)
    ignore_boxes: np.ndarray      # (I, 4)
    n_ignored_preds: int
    status: str


def prepare_page(gt: Page, pred: Page | None, ignore_areas: list[list[float]], classes: list[str],
                 covered: list[str], ignore_overlap: float) -> PreparedPage:
    cidx = {c: i for i, c in enumerate(classes)}
    covered_set = set(covered)
    ignore = [list(b) for b in ignore_areas]
    gt_boxes, gt_cls = [], []
    for r in gt.regions:
        c = r.labels[0]
        if c not in cidx:
            raise KeyError(f"ground-truth class {c} not in label set")
        if c in covered_set:
            gt_boxes.append(r.bbox)
            gt_cls.append(cidx[c])
        else:
            ignore.append(list(r.bbox))   # class not produced by this system: ignore area
    status = pred.status if pred is not None else "missing"
    preds: list[Region] = list(pred.regions) if (pred is not None and pred.status == "ok") else []

    # keep only predictions with at least one covered candidate class
    kept = []
    for r in preds:
        cand = [c for c in r.labels if c in covered_set]
        if cand:
            kept.append(Region(labels=cand, bbox=r.bbox, score=r.score, rank=r.rank, native=r.native))
    n_ignored = 0
    if kept and ignore:
        cov = coverage_matrix([r.bbox for r in kept], ignore).sum(axis=1)  # ignore areas rarely overlap
        keep_mask = cov < ignore_overlap
        n_ignored = int((~keep_mask).sum())
        kept = [r for r, k in zip(kept, keep_mask) if k]

    C = len(classes)
    comp = np.zeros((len(kept), C), dtype=bool)
    for i, r in enumerate(kept):
        for c in r.labels:
            comp[i, cidx[c]] = True
    scores = np.array([r.score if r.score is not None else 1.0 for r in kept], dtype=float)
    ranks = np.array([r.rank if r.rank is not None else i for i, r in enumerate(kept)], dtype=float)
    pb = np.asarray([r.bbox for r in kept], dtype=float).reshape(-1, 4)
    gb = np.asarray(gt_boxes, dtype=float).reshape(-1, 4)
    return PreparedPage(page_id=gt.page_id, doc_id=gt.doc_id, width=gt.width, height=gt.height,
                        gt_boxes=gb, gt_cls=np.asarray(gt_cls, dtype=int), pred_boxes=pb,
                        pred_comp=comp, pred_scores=scores, pred_rank=ranks, iou=iou_matrix(pb, gb),
                        ignore_boxes=np.asarray(ignore, dtype=float).reshape(-1, 4),
                        n_ignored_preds=n_ignored, status=status)


def compatible_iou(pp: PreparedPage) -> np.ndarray:
    """IoU restricted to label-compatible pairs (0 elsewhere), shape (P, G)."""
    if pp.iou.size == 0:
        return pp.iou
    comp = pp.pred_comp[:, pp.gt_cls]          # (P, G)
    return np.where(comp, pp.iou, 0.0)


def match_at(pp: PreparedPage, tau: float) -> list[tuple[int, int, float]]:
    """Maximum-cardinality one-to-one matching at threshold tau, ties broken by total IoU."""
    ciou = compatible_iou(pp)
    if ciou.size == 0:
        return []
    eligible = ciou >= tau - 1e-12
    if not eligible.any():
        return []
    weight = np.where(eligible, 1.0 + ciou, 0.0)
    rows, cols = linear_sum_assignment(weight, maximize=True)
    return [(int(r), int(c), float(ciou[r, c])) for r, c in zip(rows, cols) if eligible[r, c]]


def resolve_pred_classes(pp: PreparedPage, matches: list[tuple[int, int, float]]) -> np.ndarray:
    """Class assigned to each prediction: the class of its matched ground truth, otherwise the
    candidate class of the most overlapping compatible ground truth, otherwise its first candidate."""
    P = len(pp.pred_boxes)
    out = np.full(P, -1, dtype=int)
    for r, c, _ in matches:
        out[r] = pp.gt_cls[c]
    ciou = compatible_iou(pp)
    for i in range(P):
        if out[i] >= 0:
            continue
        if ciou.shape[1] and ciou[i].max() > 0:
            out[i] = pp.gt_cls[int(ciou[i].argmax())]
        else:
            out[i] = int(np.flatnonzero(pp.pred_comp[i])[0])
    return out


def greedy_match_by_score(pp: PreparedPage, tau: float) -> tuple[np.ndarray, np.ndarray]:
    """COCO-style greedy matching (predictions in decreasing score order, ties by output order).

    Returns, for each prediction, a true-positive flag and its assigned class.
    """
    P, G = pp.iou.shape
    order = np.lexsort((pp.pred_rank, -pp.pred_scores))
    ciou = compatible_iou(pp)
    taken = np.zeros(G, dtype=bool)
    tp = np.zeros(P, dtype=bool)
    cls = np.full(P, -1, dtype=int)
    for i in order:
        best, best_j = tau - 1e-12, -1
        for j in range(G):
            if not taken[j] and ciou[i, j] >= best:
                best, best_j = ciou[i, j], j
        if best_j >= 0:
            taken[best_j] = True
            tp[i] = True
            cls[i] = pp.gt_cls[best_j]
    rest = cls < 0
    if rest.any():
        resolved = resolve_pred_classes(pp, [])
        cls[rest] = resolved[rest]
    return tp, cls
