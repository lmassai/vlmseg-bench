"""Accuracy of each system as a function of the size of the ground-truth regions.

For every ground-truth region of the harmonized label set, the evaluation already stores the best
IoU with a prediction of the same class (work/stats/<system>__harmonized.npz). This script adds the
area of each region, read from the ground truth (work/gt/dad.jsonl), and reports, for bins of area
(as a percentage of the page), the share of regions that are found (best IoU >= 0.1) and localized
(best IoU >= 0.5). Only the classes covered by each system are counted, as in the evaluation.

Read-only on the existing files; it writes:
  work/report/size_analysis.json   numbers per system and bin
  work/report/fig_size.pdf         figure (regions with IoU >= 0.5)
  work/report/fig_size_found.pdf   figure (regions with IoU >= 0.1)

Usage (from the vlmseg-bench folder, after `evaluate`):
  python scripts/size_analysis.py [--config my_config.yaml]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vlmseg.config import load_config, load_labels, work_dir  # noqa: E402
from vlmseg.eval.collect import SystemStats  # noqa: E402
from vlmseg.eval.run import stats_path  # noqa: E402
from vlmseg.labels import classes_covered, map_gt_page  # noqa: E402
from vlmseg.report import figures  # noqa: E402
from vlmseg.schema import read_pages  # noqa: E402

# bin edges, in % of the page area
EDGES = [0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0]
LABELS = ["<0.1", "0.1-0.3", "0.3-1", "1-3", "3-10", ">10"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML file overriding configs/default.yaml (as in python -m vlmseg)")
    ap.add_argument("--labels")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    labels = load_labels(args.labels)
    if cfg["dataset"].get("source") == "csv":   # as in python -m vlmseg
        labels["tools"] = labels["tools_csv"]
    target = "harmonized"
    gt_pages = sorted(read_pages(work_dir(cfg, "gt") / "dad.jsonl"), key=lambda p: (p.doc_id, p.page))
    mapped = [map_gt_page(p, labels, target)[0] for p in gt_pages]
    out = {"bin_edges_percent": EDGES, "bin_labels": LABELS, "systems": {}}
    for s in cfg["report"]["systems_order"]:
        p = stats_path(cfg, s, target)
        if not p.with_suffix(".npz").exists():
            print(f"{s}: no statistics, skipped")
            continue
        st = SystemStats.load(p)
        tool = s if s in labels["tools"] else None
        covered = set(classes_covered(tool, labels, target))
        by_id = {m.page_id: m for m in mapped}
        areas, pages = [], []
        for n, pid in enumerate(st.page_ids):
            m = by_id[pid]
            pa = float(m.width) * float(m.height)
            for r in m.regions:
                if r.labels[0] in covered:
                    x1, y1, x2, y2 = r.bbox
                    areas.append(100.0 * max(0.0, x2 - x1) * max(0.0, y2 - y1) / pa)
                    pages.append(n)
        areas = np.array(areas)
        if len(areas) != len(st.loc_iou) or not np.array_equal(np.array(pages), st.loc_page):
            raise SystemExit(f"{s}: the ground truth does not match the statistics "
                             f"({len(areas)} regions vs {len(st.loc_iou)}); run evaluate again")
        b = np.clip(np.digitize(areas, EDGES[1:-1]), 0, len(LABELS) - 1)
        rec = {"n": [], "found": [], "localized": [], "mean_iou_found": []}
        for k in range(len(LABELS)):
            v = st.loc_iou[b == k]
            rec["n"].append(int(len(v)))
            rec["found"].append(float((v >= 0.1).mean()) if len(v) else None)
            rec["localized"].append(float((v >= 0.5).mean()) if len(v) else None)
            f = v[v >= 0.1]
            rec["mean_iou_found"].append(float(f.mean()) if len(f) else None)
        out["systems"][s] = rec
        row = "  ".join(f"{x:5.2f}" if x is not None else "  -  " for x in rec["localized"])
        print(f"{s:12} IoU>=0.5 by area {row}   n={rec['n']}")
    rd = work_dir(cfg, "report")
    (rd / "size_analysis.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    figures.recall_by_size(cfg, out, rd / "fig_size.pdf", key="localized")
    figures.recall_by_size(cfg, out, rd / "fig_size_found.pdf", key="found")
    print(f"written: {rd / 'size_analysis.json'}, {rd / 'fig_size.pdf'}, {rd / 'fig_size_found.pdf'}")


if __name__ == "__main__":
    main()
