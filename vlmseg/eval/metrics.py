"""Metrics computed from SystemStats, optionally with article weights (for the bootstrap)."""
from __future__ import annotations

import numpy as np

from .collect import SystemStats
from .errors import ERROR_TYPES

RECALL_POINTS = np.linspace(0.0, 1.0, 101)   # COCO interpolation


def page_weights(st: SystemStats, doc_weights: np.ndarray | None) -> np.ndarray:
    if doc_weights is None:
        return np.ones(st.n_pages)
    return doc_weights[st.doc_index].astype(float)


def _t(st: SystemStats, tau: float) -> int:
    idx = np.flatnonzero(np.isclose(st.thresholds, tau))
    if not len(idx):
        raise ValueError(f"threshold {tau} not computed")
    return int(idx[0])


def _safe_div(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / b, np.nan)


def class_counts(st: SystemStats, tau: float, w: np.ndarray) -> np.ndarray:
    """(C, 3) weighted tp, predictions, ground truth at tau."""
    return np.tensordot(w, st.counts[:, _t(st, tau)], axes=(0, 0))


def prf(st: SystemStats, tau: float = 0.5, w=None, average: str = "micro") -> dict:
    w = page_weights(st, w)
    cc = class_counts(st, tau, w)[st.covered]
    if average == "micro":
        tp, npred, ngt = cc.sum(axis=0)
        p, r = _safe_div(tp, npred), _safe_div(tp, ngt)
    else:  # macro over covered classes present in the ground truth
        keep = cc[:, 2] > 0
        p = np.nanmean(_safe_div(cc[keep, 0], cc[keep, 1]))
        r = np.nanmean(_safe_div(cc[keep, 0], cc[keep, 2]))
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"P": float(np.nan_to_num(p)), "R": float(np.nan_to_num(r)), "F1": float(np.nan_to_num(f1))}


def per_class_f1(st: SystemStats, tau: float = 0.5, w=None) -> np.ndarray:
    cc = class_counts(st, tau, page_weights(st, w))
    p, r = _safe_div(cc[:, 0], cc[:, 1]), _safe_div(cc[:, 0], cc[:, 2])
    with np.errstate(invalid="ignore"):
        f = np.where((p + r) > 0, 2 * p * r / (p + r), 0.0)
    f[~st.covered | (cc[:, 2] == 0)] = np.nan
    return f


def _interp_ap(precision: np.ndarray, recall: np.ndarray) -> float:
    if len(precision) == 0:
        return 0.0
    env = np.maximum.accumulate(precision[::-1])[::-1]
    idx = np.searchsorted(recall, RECALL_POINTS, side="left")
    vals = np.where(idx < len(env), env[np.minimum(idx, len(env) - 1)], 0.0)
    return float(vals.mean())


def ap_per_class(st: SystemStats, tau: float = 0.5, w=None, mode: str = "none") -> np.ndarray:
    """AP of each class at tau. mode 'none': single operating point; 'native': scores of the system."""
    wp = page_weights(st, w)
    cc = class_counts(st, tau, wp)
    C = len(st.classes)
    out = np.full(C, np.nan)
    use_native = mode == "native" and st.has_scores and len(st.ap_page)
    t = _t(st, tau)
    for c in range(C):
        if not st.covered[c] or cc[c, 2] <= 0:
            continue
        if use_native:
            sel = (st.ap_thr == t) & (st.ap_cls == c)
            order = np.argsort(-st.ap_score[sel], kind="stable")
            ww = wp[st.ap_page[sel]][order]
            tp = st.ap_tp[sel][order].astype(float) * ww
            ctp, call = np.cumsum(tp), np.cumsum(ww)
            keep = call > 0
            out[c] = _interp_ap(ctp[keep] / call[keep], ctp[keep] / cc[c, 2])
        else:
            tp, npred, ngt = cc[c]
            if npred <= 0:
                out[c] = 0.0
            else:
                p, r = tp / npred, tp / ngt
                out[c] = p * float((RECALL_POINTS <= r + 1e-12).sum()) / len(RECALL_POINTS)
    return out


def mean_ap(st: SystemStats, taus, w=None, mode: str = "none") -> float:
    vals = [np.nanmean(ap_per_class(st, tau, w, mode)) for tau in taus]
    return float(np.nanmean(vals))


def f1_curve(st: SystemStats, taus, w=None) -> list[float]:
    return [prf(st, tau, w)["F1"] for tau in taus]


def presence(st: SystemStats, w=None) -> dict:
    """Page-level precision and recall of class presence, macro-averaged over covered classes."""
    wp = page_weights(st, w)
    g, p = st.presence[..., 0], st.presence[..., 1]
    tp = np.tensordot(wp, (g & p).astype(float), axes=(0, 0))
    npred = np.tensordot(wp, p.astype(float), axes=(0, 0))
    ngt = np.tensordot(wp, g.astype(float), axes=(0, 0))
    keep = st.covered & (ngt > 0)
    return {"P": float(np.nanmean(_safe_div(tp[keep], npred[keep]))),
            "R": float(np.nanmean(_safe_div(tp[keep], ngt[keep])))}


def localization(st: SystemStats, w=None, detect_iou: float = 0.1, tau: float = 0.5) -> dict:
    wp = page_weights(st, w)
    wr = wp[st.loc_page] if len(st.loc_page) else np.zeros(0)
    found = st.loc_iou >= detect_iou
    wf = wr[found]
    mean_iou = float((st.loc_iou[found] * wf).sum() / wf.sum()) if wf.sum() > 0 else float("nan")
    below = float(wf[st.loc_iou[found] < tau].sum() / wf.sum()) if wf.sum() > 0 else float("nan")
    return {"mean_iou": mean_iou, "below": below, "found": float(wf.sum() / wr.sum()) if wr.sum() else float("nan"),
            "recall": prf(st, tau, w)["R"]}


def error_shares(st: SystemStats, w=None) -> dict:
    wp = page_weights(st, w)
    tot = np.tensordot(wp, st.errors.astype(float), axes=(0, 0))
    s = tot.sum()
    return {k: float(tot[i] / s) if s > 0 else 0.0 for i, k in enumerate(ERROR_TYPES)}


def page_status_shares(st: SystemStats, w=None) -> dict:
    wp = page_weights(st, w)
    st_arr = np.array(st.status)
    return {k: float(wp[st_arr == k].sum() / wp.sum()) for k in ("ok", "invalid", "missing")}


def mean_time(st: SystemStats) -> float:
    t = st.time_s[np.isfinite(st.time_s)]
    return float(t.mean()) if len(t) else float("nan")


def area_metrics(st: SystemStats, w=None) -> dict:
    wp = page_weights(st, w)
    a = np.tensordot(wp, st.area.astype(float), axes=(0, 0))      # (C, 3)
    inter, pa, ga = a[:, 0], a[:, 1], a[:, 2]
    keep = st.covered & (ga > 0)
    p, r = _safe_div(inter, pa), _safe_div(inter, ga)
    with np.errstate(invalid="ignore"):
        f = np.where(np.nan_to_num(p + r) > 0, 2 * p * r / (p + r), 0.0)
        iou = _safe_div(inter, pa + ga - inter)
    return {"F1": float(np.nanmean(np.nan_to_num(f[keep]))), "IoU": float(np.nanmean(np.nan_to_num(iou[keep]))),
            "per_class_F1": np.where(keep, np.nan_to_num(f), np.nan).tolist()}


def class_coverage_counts(st: SystemStats, tau: float = 0.5, mode: str = "none") -> dict:
    """For the full-taxonomy table: classes never predicted and classes never correctly predicted."""
    cc = class_counts(st, tau, page_weights(st, None))
    present = cc[:, 2] > 0
    never_pred = int(((cc[:, 1] == 0) & present).sum())
    ap = ap_per_class(st, tau, None, mode)
    ap_zero = int(((np.nan_to_num(ap) == 0) & present).sum())
    return {"classes_in_gt": int(present.sum()), "not_predicted": never_pred, "ap_zero": ap_zero}


def summary(st: SystemStats, eval_cfg: dict, w=None) -> dict:
    mode = eval_cfg.get("ap_scores", "none")
    out = {"system": st.system, "label_set": st.label_set}
    out.update({f"{k}": v for k, v in prf(st, 0.5, w).items()})
    out["macro_F1"] = prf(st, 0.5, w, average="macro")["F1"]
    out["mAP50"] = mean_ap(st, [0.5], w, mode)
    out["mAP50_95"] = mean_ap(st, eval_cfg["iou_thresholds"], w, mode)
    out["area_F1"] = area_metrics(st, w)["F1"]
    out["time_s"] = mean_time(st)
    return out
