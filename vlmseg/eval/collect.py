"""Per-page sufficient statistics of one system on one label set.

All the metrics of the paper are computed from these arrays, which makes the article-level
bootstrap cheap: a resample is just a vector of weights over articles.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..labels import classes_covered, label_set, map_gt_page
from ..schema import Page, read_pages
from .area import page_area_counts
from .errors import ERROR_TYPES, page_errors
from .matching import PreparedPage, compatible_iou, greedy_match_by_score, match_at, prepare_page, resolve_pred_classes


@dataclass
class SystemStats:
    system: str
    label_set: str
    classes: list[str]
    covered: np.ndarray            # (C,) bool
    thresholds: np.ndarray         # (T,)
    page_ids: list[str]
    doc_ids: list[str]
    doc_index: np.ndarray          # (N,) article index of each page
    status: list[str]              # (N,)
    time_s: np.ndarray             # (N,) nan when unknown
    counts: np.ndarray             # (N, T, C, 3): tp, predictions, ground truth
    presence: np.ndarray           # (N, C, 2): ground truth present, prediction present
    loc_page: np.ndarray           # (R,) page of each ground-truth region
    loc_cls: np.ndarray            # (R,)
    loc_iou: np.ndarray            # (R,) best IoU with a compatible prediction
    errors: np.ndarray             # (N, K)
    area: np.ndarray               # (N, C, 3): intersection, prediction, ground truth
    ignored_preds: np.ndarray      # (N,)
    ap_page: np.ndarray = field(default_factory=lambda: np.zeros(0, int))   # native-score AP records
    ap_thr: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    ap_cls: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    ap_score: np.ndarray = field(default_factory=lambda: np.zeros(0, float))
    ap_tp: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    has_scores: bool = False
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ io
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {k: getattr(self, k) for k in (
            "covered", "thresholds", "doc_index", "time_s", "counts", "presence", "loc_page", "loc_cls",
            "loc_iou", "errors", "area", "ignored_preds", "ap_page", "ap_thr", "ap_cls", "ap_score", "ap_tp")}
        np.savez_compressed(path.with_suffix(".npz"), **arrays)
        meta = {"system": self.system, "label_set": self.label_set, "classes": self.classes,
                "page_ids": self.page_ids, "doc_ids": self.doc_ids, "status": self.status,
                "has_scores": self.has_scores, "error_types": ERROR_TYPES, "meta": self.meta}
        path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> "SystemStats":
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        a = np.load(path.with_suffix(".npz"))
        return SystemStats(system=meta["system"], label_set=meta["label_set"], classes=meta["classes"],
                           page_ids=meta["page_ids"], doc_ids=meta["doc_ids"], status=meta["status"],
                           has_scores=meta["has_scores"], meta=meta["meta"],
                           **{k: a[k] for k in a.files})

    @property
    def n_pages(self) -> int:
        return len(self.page_ids)

    @property
    def n_docs(self) -> int:
        return int(self.doc_index.max()) + 1 if len(self.doc_index) else 0


def _presence(pp: PreparedPage, C: int) -> np.ndarray:
    out = np.zeros((C, 2), dtype=bool)
    gt_classes = set(pp.gt_cls.tolist())
    out[list(gt_classes), 0] = True
    for i in range(len(pp.pred_boxes)):
        cand = set(np.flatnonzero(pp.pred_comp[i]).tolist())
        hit = cand & gt_classes
        for c in (hit or {min(cand)}):
            out[c, 1] = True
    return out


def collect(gt_path: str | Path, pred_path: str | Path | None, labels_cfg: dict, target: str,
            system: str, tool: str | None, eval_cfg: dict, preds: dict[str, Page] | None = None) -> SystemStats:
    """Compute the per-page statistics of `system` against the DAD ground truth.

    tool: name of the dedicated tool (for the classes it covers), or None for a VLM.
    """
    ls = label_set(labels_cfg, target)
    C = len(ls.classes)
    covered = classes_covered(tool, labels_cfg, target)
    covered_mask = np.array([c in covered for c in ls.classes])
    thresholds = np.array(sorted(set(eval_cfg["iou_thresholds"]) | set(eval_cfg["f1_curve_thresholds"])))
    T = len(thresholds)
    if preds is None:
        preds = {p.page_id: p for p in read_pages(pred_path)} if pred_path else {}

    gt_pages = sorted(read_pages(gt_path), key=lambda p: (p.doc_id, p.page))
    doc_order: dict[str, int] = {}
    N = len(gt_pages)
    counts = np.zeros((N, T, C, 3), dtype=np.int32)
    presence = np.zeros((N, C, 2), dtype=bool)
    errors = np.zeros((N, len(ERROR_TYPES)), dtype=np.int32)
    area = np.zeros((N, C, 3), dtype=np.int64)
    ignored = np.zeros(N, dtype=np.int32)
    time_s = np.full(N, np.nan)
    status, page_ids, doc_ids, doc_index = [], [], [], np.zeros(N, dtype=int)
    loc_page, loc_cls, loc_iou = [], [], []
    ap_rec: list[tuple] = []
    has_scores = False
    extra_pages = set(preds) - {p.page_id for p in gt_pages}

    from tqdm import tqdm
    for n, gt in enumerate(tqdm(gt_pages, desc=f"evaluate {system}/{target}", unit=" pages", mininterval=1.0)):
        doc_index[n] = doc_order.setdefault(gt.doc_id, len(doc_order))
        page_ids.append(gt.page_id)
        doc_ids.append(gt.doc_id)
        mapped, ignore = map_gt_page(gt, labels_cfg, target)
        pred = preds.get(gt.page_id)
        pp = prepare_page(mapped, pred, ignore, ls.classes, covered, eval_cfg["ignore_overlap"])
        status.append(pp.status)
        ignored[n] = pp.n_ignored_preds
        if pred is not None and pred.time_s is not None:
            time_s[n] = pred.time_s
        if pred is not None and any(r.score is not None for r in pred.regions):
            has_scores = True

        gt_count = np.bincount(pp.gt_cls, minlength=C)
        for t, tau in enumerate(thresholds):
            m = match_at(pp, float(tau))
            pc = resolve_pred_classes(pp, m)
            counts[n, t, :, 0] = np.bincount([pp.gt_cls[c] for _, c, _ in m], minlength=C) if m else 0
            counts[n, t, :, 1] = np.bincount(pc, minlength=C) if len(pc) else 0
            counts[n, t, :, 2] = gt_count
            if eval_cfg.get("ap_scores", "none") == "native" and tau in eval_cfg["iou_thresholds"]:
                tp, cls = greedy_match_by_score(pp, float(tau))
                for i in range(len(tp)):
                    ap_rec.append((n, t, int(cls[i]), float(pp.pred_scores[i]), bool(tp[i])))
        presence[n] = _presence(pp, C)
        ciou = compatible_iou(pp)
        for j in range(len(pp.gt_boxes)):
            loc_page.append(n)
            loc_cls.append(int(pp.gt_cls[j]))
            loc_iou.append(float(ciou[:, j].max()) if ciou.shape[0] else 0.0)
        e = page_errors(pp, eval_cfg["detect_iou"], eval_cfg["cover_threshold"])
        errors[n] = [e[k] for k in ERROR_TYPES]
        area[n] = page_area_counts(pp, C, eval_cfg["area_scale"])

    rec = np.array(ap_rec, dtype=object).reshape(-1, 5)
    meta = {"extra_pred_pages": len(extra_pages), "covered": covered,
            "parse": _parse_summary(preds.values())}
    return SystemStats(
        system=system, label_set=target, classes=ls.classes, covered=covered_mask, thresholds=thresholds,
        page_ids=page_ids, doc_ids=doc_ids, doc_index=doc_index, status=status, time_s=time_s,
        counts=counts, presence=presence, loc_page=np.array(loc_page, int), loc_cls=np.array(loc_cls, int),
        loc_iou=np.array(loc_iou, float), errors=errors, area=area, ignored_preds=ignored,
        ap_page=rec[:, 0].astype(int), ap_thr=rec[:, 1].astype(int), ap_cls=rec[:, 2].astype(int),
        ap_score=rec[:, 3].astype(float), ap_tp=rec[:, 4].astype(bool), has_scores=has_scores, meta=meta)


def _parse_summary(pages) -> dict:
    """Aggregate the parsing diagnostics stored by the VLM parser in page.meta."""
    out: dict[str, int] = {}
    for p in pages:
        for k, v in (p.meta.get("parse") or {}).items():
            if isinstance(v, (int, bool)):
                out[k] = out.get(k, 0) + int(v)
            elif isinstance(v, str):
                key = f"{k}={v}"
                out[key] = out.get(key, 0) + 1
    return out
