"""Evaluation of all systems and bootstrap of the main metrics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..config import work_dir
from ..schema import read_pages
from . import metrics as M
from .bootstrap import bootstrap, check_same_articles, paired_difference, resample_weights
from .collect import SystemStats, collect


def stats_path(cfg: dict, system: str, target: str) -> Path:
    return work_dir(cfg, "stats") / f"{system}__{target}"


def evaluate_system(cfg: dict, labels_cfg: dict, system: str, target: str, gt_path, pred_path,
                    restrict_to_pred_pages: bool = False, page_ids: set[str] | None = None) -> SystemStats:
    """Collect and save the statistics of one system. With restrict_to_pred_pages (pilot runs),
    only the pages present in the predictions file are evaluated; page_ids restricts the
    evaluation to a given set of pages (the same for all systems)."""
    tool = system if system in labels_cfg["tools"] else None
    gt_use = gt_path
    if restrict_to_pred_pages or page_ids is not None:
        ids = {p.page_id for p in read_pages(pred_path)} if restrict_to_pred_pages else set(page_ids)
        if page_ids is not None:
            ids &= set(page_ids)
        tmp = work_dir(cfg, "tmp") / f"gt_subset__{system}__{target}.jsonl"
        from ..schema import write_pages
        write_pages(tmp, (p for p in read_pages(gt_path) if p.page_id in ids))
        gt_use = tmp
    st = collect(gt_use, pred_path, labels_cfg, target, system, tool, cfg["eval"])
    st.save(stats_path(cfg, system, target))
    return st


# metrics that get a confidence interval
def _main_metrics(eval_cfg: dict) -> dict:
    mode = eval_cfg.get("ap_scores", "none")
    taus = eval_cfg["iou_thresholds"]
    return {
        "F1": lambda s, w: M.prf(s, 0.5, w)["F1"],
        "mAP50": lambda s, w: M.mean_ap(s, [0.5], w, mode),
        "mAP50_95": lambda s, w: M.mean_ap(s, taus, w, mode),
        "area_F1": lambda s, w: M.area_metrics(s, w)["F1"],
        "presence_R": lambda s, w: M.presence(s, w)["R"],
        "mean_iou": lambda s, w: M.localization(s, w, eval_cfg["detect_iou"])["mean_iou"],
    }


def run_bootstrap(cfg: dict, stats: dict[str, SystemStats], comparisons: list[tuple[str, str]] | None = None) -> dict:
    """Confidence intervals of the main metrics for every system and paired differences."""
    systems = list(stats)
    check_same_articles(*stats.values())
    b = cfg["eval"]["bootstrap"]
    first = stats[systems[0]]
    weights = resample_weights(first.n_docs, b["resamples"], b["seed"])
    metric_fns = _main_metrics(cfg["eval"])
    from tqdm import tqdm
    res = {}
    for s in tqdm(systems, desc=f"bootstrap ({b['resamples']} resamples)", unit=" systems"):
        res[s] = {m: bootstrap(stats[s], fn, weights) for m, fn in metric_fns.items()}
    out = {"resamples": b["resamples"], "unit": b["unit"], "systems": {}, "comparisons": []}
    for s in systems:
        out["systems"][s] = {m: {k: v for k, v in r.items() if k != "dist"} for m, r in res[s].items()}
    family = cfg["report"]["family"]
    if comparisons is None:   # best tool vs best VLM on each metric, plus every VLM vs the best tool
        comparisons = []
        for m in metric_fns:
            tools = [s for s in systems if family.get(s) == "tool"]
            vlms = [s for s in systems if family.get(s) == "vlm"]
            if tools and vlms:
                bt = max(tools, key=lambda s: res[s][m]["value"])
                for v in vlms:
                    comparisons.append((bt, v, m))
    for a, bb, m in comparisons:
        d = paired_difference(res[a][m], res[bb][m])
        out["comparisons"].append({"a": a, "b": bb, "metric": m, **d})
    return out


def full_report(cfg: dict, stats: dict[str, SystemStats]) -> dict:
    """All point estimates needed for the tables and figures of the paper."""
    ec = cfg["eval"]
    mode = ec.get("ap_scores", "none")
    out = {}
    for s, st in stats.items():
        r = M.summary(st, ec)
        r["per_class_AP50"] = M.ap_per_class(st, 0.5, None, mode).tolist()
        r["per_class_F1"] = M.per_class_f1(st, 0.5).tolist()
        r["f1_curve"] = M.f1_curve(st, ec["f1_curve_thresholds"])
        r["presence"] = M.presence(st)
        r["localization"] = M.localization(st, None, ec["detect_iou"])
        r["errors"] = M.error_shares(st)
        r["error_counts"] = dict(zip(st.meta.get("error_types", []) or list(M.ERROR_TYPES),
                                     st.errors.sum(axis=0).tolist()))
        r["status"] = M.page_status_shares(st)
        r["area"] = M.area_metrics(st)
        r["coverage"] = M.class_coverage_counts(st, 0.5, mode)
        r["classes"] = st.classes
        r["covered"] = st.covered.tolist()
        r["ignored_predictions"] = int(st.ignored_preds.sum())
        r["parse"] = st.meta.get("parse", {})
        r["pages"] = st.n_pages
        out[s] = r
    return out


def save_json(obj, path: Path) -> None:
    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    path.write_text(json.dumps(obj, indent=1, default=default), encoding="utf-8")
