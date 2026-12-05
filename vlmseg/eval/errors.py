"""Structural error analysis (error types of the LED benchmark, adapted to real predictions).

Errors are counted as events at tau = 0.5, after the one-to-one matching. Each unmatched
ground-truth region and each unmatched prediction is explained by exactly one event, assigned
in the following order of precedence:

1. merge          a prediction covers (>= cover_threshold of their area) two or more ground-truth
                  regions, at least one of which is unmatched; one event per prediction;
2. split          an unmatched ground-truth region contains (>= cover_threshold of their area)
                  two or more unmatched predictions of a compatible class; one event per region;
3. misclassification
                  an unmatched ground-truth region overlaps an unmatched prediction of another
                  class with IoU >= 0.5 (or, for remaining regions, IoU >= detect_iou);
4. size           an unmatched ground-truth region overlaps a prediction of a compatible class
                  with detect_iou <= IoU < 0.5;
5. missing        an unmatched ground-truth region with IoU < detect_iou with every prediction;
6. duplicate      an unmatched prediction overlapping (IoU >= detect_iou, compatible class) a
                  ground-truth region that is already matched (an extra imprecise prediction on a
                  region that is already explained counts as a size error);
7. hallucination  an unmatched prediction with IoU < detect_iou with every ground-truth region.
Remaining unmatched predictions overlapping a ground-truth region of another class are counted
as misclassifications.
"""
from __future__ import annotations

import numpy as np

from ..geometry import coverage_matrix
from .matching import PreparedPage, compatible_iou, match_at

ERROR_TYPES = ["missing", "hallucination", "size", "split", "merge", "misclassification", "duplicate"]


def page_errors(pp: PreparedPage, detect_iou: float = 0.1, cover: float = 0.8,
                tau: float = 0.5) -> dict[str, int]:
    out = {k: 0 for k in ERROR_TYPES}
    P, G = len(pp.pred_boxes), len(pp.gt_boxes)
    if G == 0 and P == 0:
        return out
    if P == 0:
        out["missing"] = G
        return out
    if G == 0:
        out["hallucination"] = P
        return out

    matches = match_at(pp, tau)
    matched_p = {r for r, _, _ in matches}
    matched_g = {c for _, c, _ in matches}
    iou = pp.iou
    ciou = compatible_iou(pp)
    comp = pp.pred_comp[:, pp.gt_cls]
    cov_p = coverage_matrix(pp.pred_boxes, pp.gt_boxes)   # |p ∩ g| / |p|
    cov_g = coverage_matrix(pp.gt_boxes, pp.pred_boxes)   # |g ∩ p| / |g|
    expl_g = set(matched_g)
    expl_p = set(matched_p)

    # 1. merges (one event per merging prediction)
    for i in range(P):
        covered = np.flatnonzero(cov_g[:, i] >= cover)
        if len(covered) >= 2 and any(g not in matched_g for g in covered):
            out["merge"] += 1
            expl_g.update(int(g) for g in covered if g not in matched_g)
            expl_p.add(i)
    # 2. splits (one event per split ground-truth region)
    for g in range(G):
        if g in expl_g:
            continue
        frags = [i for i in range(P) if i not in expl_p and comp[i, g] and cov_p[i, g] >= cover]
        if len(frags) >= 2:
            out["split"] += 1
            expl_g.add(g)
            expl_p.update(frags)
    # 3. misclassifications with IoU >= tau
    for g in range(G):
        if g in expl_g:
            continue
        cands = [i for i in range(P) if i not in expl_p and not comp[i, g] and iou[i, g] >= tau]
        if cands:
            best = max(cands, key=lambda i: iou[i, g])
            out["misclassification"] += 1
            expl_g.add(g)
            expl_p.add(best)
    # 4. size errors
    for g in range(G):
        if g in expl_g:
            continue
        cands = [i for i in range(P) if ciou[i, g] >= detect_iou]
        if cands:
            free = [i for i in cands if i not in expl_p]
            best = max(free or cands, key=lambda i: ciou[i, g])
            out["size"] += 1
            expl_g.add(g)
            if free:
                expl_p.add(best)
    # 5. missing, or misclassified with low overlap
    for g in range(G):
        if g in expl_g:
            continue
        if iou[:, g].max() < detect_iou:
            out["missing"] += 1
        else:
            out["misclassification"] += 1
            free = [i for i in range(P) if i not in expl_p and iou[i, g] >= detect_iou]
            if free:
                expl_p.add(max(free, key=lambda i: iou[i, g]))
        expl_g.add(g)
    # 6-7. remaining predictions
    for i in range(P):
        if i in expl_p:
            continue
        if ciou[i].max() >= detect_iou:
            g = int(ciou[i].argmax())
            out["duplicate" if g in matched_g else "size"] += 1
        elif iou[i].max() < detect_iou:
            out["hallucination"] += 1
        else:
            out["misclassification"] += 1
    return out
