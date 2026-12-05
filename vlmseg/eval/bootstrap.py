"""Article-level bootstrap: confidence intervals and paired comparisons.

Pages of the same article share layout and typography, so they are not independent: the
resampling unit is the article. A resample is a vector of multiplicities over articles; every
metric is recomputed from the per-page statistics with these weights. The same resamples are
used for all systems, which makes the comparisons paired.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from .collect import SystemStats


def resample_weights(n_docs: int, resamples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_docs, np.full(n_docs, 1.0 / n_docs), size=resamples).astype(float)


def bootstrap(st: SystemStats, metric: Callable[[SystemStats, np.ndarray | None], float],
              weights: np.ndarray, alpha: float = 0.05) -> dict:
    point = metric(st, None)
    dist = np.array([metric(st, w) for w in weights])
    lo, hi = np.nanpercentile(dist, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"value": float(point), "lo": float(lo), "hi": float(hi), "dist": dist}


def paired_difference(a: dict, b: dict, alpha: float = 0.05) -> dict:
    """Difference a - b from two bootstrap results computed on the same resamples."""
    d = a["dist"] - b["dist"]
    lo, hi = np.nanpercentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p_two_sided = 2 * min(np.mean(d <= 0), np.mean(d >= 0))
    return {"diff": a["value"] - b["value"], "lo": float(lo), "hi": float(hi),
            "p": float(min(1.0, p_two_sided))}


def check_same_articles(*stats: SystemStats) -> None:
    ref = stats[0].doc_ids
    for s in stats[1:]:
        if s.doc_ids != ref:
            raise ValueError(f"{s.system} was not evaluated on the same pages as {stats[0].system}")
