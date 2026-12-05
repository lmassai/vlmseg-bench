"""Pages for the qualitative figure: candidates where a VLM fails visibly, and the final figure.

Two uses.

1. Candidates (default). For every VLM and every page, the script compares the VLM with a reference
   tool (MinerU by default) and the ground truth, and lists the pages where the VLM recognizes the
   classes on the page (presence recall >= 0.75) but delimits the regions badly (page F1 at IoU 0.5
   <= 0.2) while the tool does well (page F1 >= 0.5). For each VLM it draws a contact sheet with
   the best candidates (ground truth | tool | VLM), to choose the page by eye, and it writes a CSV
   with the metrics and the error types of every page of every system. The CSV also gives the
   dominant error type of each page, so that the chosen page can be one whose errors are typical of
   the model (its most frequent error type over the whole dataset) rather than the single worst page.

       python scripts/find_examples.py
       python scripts/find_examples.py --top 12 --tool mineru

2. Final figure, on the page chosen by the authors:

       python scripts/find_examples.py --page <page_id> --systems mineru glm46v gemma4
       python scripts/find_examples.py --page <page_id> --systems mineru gemma4 --crop 0 0 1 0.5
       python scripts/find_examples.py --page <page_id> --systems glm46v internvl35 --labels --overlap   (style of the paper)
       python scripts/find_examples.py --page <page_id> --systems mineru ppstructure textract grobid --no-gt --labels --out fig_tools_example --export

   Panels: ground truth, then one panel per system. Boxes matched with IoU >= 0.5 to a ground-truth
   region of the same class are blue and solid; the others are orange and dashed. --labels writes
   the class of each box (readable only on large panels or crops). --crop x1 y1 x2 y2 shows a part
   of the page, in fractions of its width and height. --no-gt leaves out the ground-truth panel (e.g.
   for a figure of the tools next to one of the VLMs on the same page); --out names the files;
   --export also writes page_<page_id>.json with the ground truth and the predictions of the systems
   on that page, so that the figure can be redrawn elsewhere.

Everything goes to <work>/report/examples/. Nothing is sent to Ollama: the script only reads the
predictions already built (build-vlm, convert-tools), so it can run while the VLMs are running.
A configuration file other than configs/default.yaml is passed with --config, as in python -m vlmseg.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from vlmseg.config import load_config, load_labels, work_dir  # noqa: E402
from vlmseg.eval.errors import ERROR_TYPES, page_errors  # noqa: E402
from vlmseg.eval.matching import compatible_iou, match_at, prepare_page  # noqa: E402
from vlmseg.labels import classes_covered, label_set, map_gt_page  # noqa: E402
from vlmseg.schema import read_pages  # noqa: E402

TARGET = "harmonized"
SHORT = {"title": "Title", "author": "Author", "affiliation": "Affil.", "abstract": "Abstract",
         "section_heading": "Heading", "body_text": "Body", "list": "List", "figure": "Figure", "table": "Table",
         "caption": "Caption", "equation": "Eq.", "reference": "Ref."}
STYLE = {"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42}   # same look on every computer


def find_pred_file(dirs: list[Path], system: str) -> Path | None:
    for d in dirs:
        f = d / f"{system}__{TARGET}.jsonl"
        if f.exists():
            return f
    return None


def page_metrics(pp, cfg) -> dict:
    """Metrics of one system on one page (its covered classes only)."""
    P, G = len(pp.pred_boxes), len(pp.gt_boxes)
    tp = len(match_at(pp, 0.5)) if P and G else 0
    gt_classes = set(int(c) for c in pp.gt_cls)
    pred_classes = set(int(c) for c in np.flatnonzero(pp.pred_comp.any(axis=0))) if P else set()
    pres_r = len(gt_classes & pred_classes) / len(gt_classes) if gt_classes else float("nan")
    if P and G:
        best = compatible_iou(pp).max(axis=0)           # best IoU of each GT region with a compatible prediction
        found = best[best >= cfg["eval"]["detect_iou"]]
        miou = float(found.mean()) if len(found) else 0.0
    else:
        miou = 0.0
    err = page_errors(pp, cfg["eval"]["detect_iou"], cfg["eval"]["cover_threshold"]) if (P or G) else {}
    dominant = max(err, key=err.get) if err and max(err.values()) > 0 else ""
    return {"n_gt": G, "n_pred": P, "tp": tp, "f1": 2 * tp / (P + G) if (P + G) else float("nan"),
            "presence_recall": pres_r, "mean_iou_found": miou, "dominant_error": dominant,
            **{f"err_{k}": err.get(k, 0) for k in ERROR_TYPES}}


def prepared(gt_page, pred_page, system, labels_cfg, classes, cfg):
    mapped, ignore = map_gt_page(gt_page, labels_cfg, TARGET)
    tool = system if system in labels_cfg["tools"] else None
    return mapped, prepare_page(mapped, pred_page, ignore, classes, classes_covered(tool, labels_cfg, TARGET),
                                cfg["eval"]["ignore_overlap"])


def page_image(cfg, gt_page):
    from vlmseg.names import resolve_pdf
    from vlmseg.raster import load_page_image
    pdf = resolve_pdf(cfg["paths"]["pdf_dir"], cfg["paths"]["pdf_pattern"], gt_page.doc_id)
    if pdf is None:
        return None
    return load_page_image("pdf", pdf_path=pdf, page=gt_page.page, dpi=cfg["dataset"].get("gt_dpi", 200)).convert("L")


def draw_panel(ax, image, W, H, title, boxes, ok=None, classes_of=None, gt=False, crop=None, labels=False, fs=7,
               err_color=None):
    import matplotlib.pyplot as plt
    from vlmseg.report.figures import ERR_COLOR, GRID, GT_COLOR, OK_COLOR
    if image is not None:
        ax.imshow(image, extent=(0, W, H, 0), cmap="gray", vmin=0, vmax=255)
    x0, y0, x1, y1 = (0, 0, W, H) if crop is None else (crop[0] * W, crop[1] * H, crop[2] * W, crop[3] * H)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.set_title(title, fontsize=fs)
    placed = []
    for i, b in enumerate(boxes):
        bx1, by1, bx2, by2 = b
        if gt:
            color, style = GT_COLOR, "-"
        else:
            good = ok[i]
            color, style = (OK_COLOR, "-") if good else (err_color or ERR_COLOR, (0, (3, 1.5)))
        ax.add_patch(plt.Rectangle((bx1, by1), bx2 - bx1, by2 - by1, fill=False, edgecolor=color,
                                   linewidth=0.8, linestyle=style))
        if labels and classes_of is not None:
            lx, ly = bx1 + 6, by1 + 6
            text = SHORT.get(classes_of[i], classes_of[i])
            labw = len(text) * (fs - 1.2) * 0.62 * W / 140      # approximate width of the label, in page pixels
            moved = True
            while moved:                      # labels on the same line that would overlap: move this one to the right
                moved = False
                for px, py, pw in placed:
                    if abs(ly - py) < 60 and lx < px + pw and px < lx + labw:
                        lx, moved = px + pw + 25, True
            placed.append((lx, ly, labw))
            ax.text(lx, ly, SHORT.get(classes_of[i], classes_of[i]), fontsize=fs - 1.2, color=color,
                    va="top", ha="left", clip_on=True,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.7))


def panel_data(pp, classes, overlap=None):
    """Boxes, whether each is right, and its class. Right = matched at IoU 0.5 (as in the metrics) or, with
    overlap=t, overlapping a ground-truth region of the same class with IoU >= t (the figure of the paper, t = 0.1)."""
    if overlap is not None:
        ciou = compatible_iou(pp) if len(pp.pred_boxes) and len(pp.gt_boxes) else None
        ok = [bool(ciou is not None and ciou[i].max() >= overlap) for i in range(len(pp.pred_boxes))]
    else:
        good = {r for r, _, _ in match_at(pp, 0.5)} if len(pp.pred_boxes) and len(pp.gt_boxes) else set()
        ok = [i in good for i in range(len(pp.pred_boxes))]
    # a tool label covering two classes (e.g. MinerU "title": title and section heading) is shown as both
    pred_cls = ["/".join(SHORT.get(classes[int(k)], classes[int(k)]) for k in np.flatnonzero(row)) if row.any() else "?"
                for row in pp.pred_comp]
    return list(map(list, pp.pred_boxes)), ok, pred_cls


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML file overriding configs/default.yaml (as in python -m vlmseg)")
    ap.add_argument("--pred-dirs", nargs="+", help="folders with the prediction files, searched in order "
                                                  "(default: the pred folder of the configuration)")
    ap.add_argument("--tool", default="mineru", help="reference tool for the comparison (default: mineru)")
    ap.add_argument("--top", type=int, default=8, help="candidates per VLM in the contact sheets (default: 8)")
    ap.add_argument("--min-regions", type=int, default=6, help="minimum ground-truth regions of a candidate page")
    ap.add_argument("--min-presence", type=float, default=0.75, help="minimum presence recall of the VLM (default 0.75)")
    ap.add_argument("--max-f1", type=float, default=0.2, help="maximum page F1 of the VLM (default 0.2)")
    ap.add_argument("--min-tool-f1", type=float, default=0.5, help="minimum page F1 of the tool (default 0.5)")
    ap.add_argument("--page", help="page_id of the final figure")
    ap.add_argument("--systems", nargs="+", help="systems of the final figure, in order (e.g. mineru glm46v gemma4)")
    ap.add_argument("--crop", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                    help="part of the page to show, in fractions (e.g. 0 0 1 0.5 = upper half)")
    ap.add_argument("--labels", action="store_true", help="write the class of each box")
    ap.add_argument("--no-gt", action="store_true", help="leave out the ground-truth panel")
    ap.add_argument("--overlap", action="store_true",
                    help="blue = box overlapping a ground-truth region of the same class (IoU >= eval.detect_iou, 0.1), "
                         "orange = no overlap; this is the style of the figure in the paper (default: blue = matched at 0.5)")
    ap.add_argument("--out", help="name of the figure files (default: figure_<page_id>)")
    ap.add_argument("--export", action="store_true", help="also write page_<page_id>.json (ground truth and predictions)")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update(STYLE)

    cfg = load_config(args.config)
    labels_cfg = load_labels()
    classes = label_set(labels_cfg, TARGET).classes
    names = cfg["report"]["display_names"]
    fam = cfg["report"]["family"]
    dirs = [Path(d) for d in args.pred_dirs] if args.pred_dirs else [work_dir(cfg, "pred")]
    out = work_dir(cfg, "report") / "examples"
    out.mkdir(parents=True, exist_ok=True)
    gt_pages = {p.page_id: p for p in read_pages(work_dir(cfg, "gt") / "dad.jsonl")}

    def load(system):
        f = find_pred_file(dirs, system)
        if f is None:
            return None
        return {p.page_id: p for p in read_pages(f)}

    # ---------------------------------------------------------------- final figure
    if args.page:
        if not args.systems:
            sys.exit("--page needs --systems (e.g. --systems mineru glm46v gemma4)")
        gt_page = gt_pages.get(args.page)
        if gt_page is None:
            sys.exit(f"page {args.page} not in the ground truth")
        image = page_image(cfg, gt_page)
        W, H = gt_page.width, gt_page.height
        mapped, _ = map_gt_page(gt_page, labels_cfg, TARGET)
        panels = [] if args.no_gt else [("Ground truth", [r.bbox for r in mapped.regions], None,
                                         [r.labels[0] for r in mapped.regions], True)]
        export = {"gt": gt_page.to_dict(), "preds": {}}
        for s in args.systems:
            preds = load(s)
            if preds is None or args.page not in preds:
                sys.exit(f"no predictions of {s} for page {args.page}")
            export["preds"][s] = preds[args.page].to_dict()
            _, pp = prepared(gt_page, preds[args.page], s, labels_cfg, classes, cfg)
            boxes, ok, pcls = panel_data(pp, classes, cfg["eval"]["detect_iou"] if args.overlap else None)
            panels.append((names.get(s, s), boxes, ok, pcls, False))
        crop = args.crop
        asp = ((crop[3] - crop[1]) * H) / ((crop[2] - crop[0]) * W) if crop else H / W
        n = len(panels)
        fig, axes = plt.subplots(1, n, figsize=(7.0, 7.0 / max(n, 3) * asp + 0.35), squeeze=False)
        for ax, (title, boxes, ok, pcls, is_gt) in zip(axes[0], panels):
            draw_panel(ax, image, W, H, title, boxes, ok, pcls, gt=is_gt, crop=crop, labels=args.labels, fs=8,
                       )
        fig.tight_layout(pad=0.3, w_pad=0.6)
        stem = args.out or (f"figure_{args.page}" + ("_crop" if crop else ""))
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{stem}.{ext}", bbox_inches="tight", dpi=200)
        plt.close(fig)
        print(f"written {out / (stem + '.pdf')} and .png")
        if args.export:
            import json
            f = out / f"page_{args.page}.json"
            f.write_text(json.dumps(export, ensure_ascii=False), encoding="utf-8")
            print(f"written {f}")
        return

    # ---------------------------------------------------------------- candidates
    systems = [s for s in cfg["vlm"]["models"]] + [t for t in labels_cfg["tools"]]
    preds = {s: load(s) for s in systems}
    preds = {s: p for s, p in preds.items() if p is not None}
    if args.tool not in preds:
        sys.exit(f"no predictions of the reference tool {args.tool} in {', '.join(map(str, dirs))}")
    vlms = [s for s in preds if fam.get(s) == "vlm"]
    if not vlms:
        sys.exit(f"no VLM predictions in {', '.join(map(str, dirs))}")
    common = set.intersection(*(set(preds[s]) for s in vlms + [args.tool])) & set(gt_pages)
    print(f"{len(common)} pages with predictions of {', '.join(vlms)} and {args.tool}")

    rows, per_sys = [], {s: [] for s in vlms}
    totals = {s: Counter() for s in preds}
    for pid in sorted(common):
        gt_page = gt_pages[pid]
        tool_pp = prepared(gt_page, preds[args.tool][pid], args.tool, labels_cfg, classes, cfg)[1]
        tool_m = page_metrics(tool_pp, cfg)
        for s in preds:
            if pid not in preds[s]:
                continue
            pp = tool_pp if s == args.tool else prepared(gt_page, preds[s][pid], s, labels_cfg, classes, cfg)[1]
            m = tool_m if s == args.tool else page_metrics(pp, cfg)
            totals[s].update({k: m[f"err_{k}"] for k in ERROR_TYPES})
            row = {"page_id": pid, "system": s, "status": preds[s][pid].status, **m,
                   f"{args.tool}_f1": tool_m["f1"]}
            rows.append(row)
            if s in vlms and preds[s][pid].status == "ok" and m["n_gt"] >= args.min_regions \
                    and m["presence_recall"] >= args.min_presence and m["f1"] <= args.max_f1 \
                    and tool_m["f1"] >= args.min_tool_f1:
                score = (tool_m["f1"] - m["f1"]) * m["presence_recall"]
                per_sys[s].append((score, pid, m, tool_m))

    typical = {s: (max(c, key=c.get) if sum(c.values()) else "") for s, c in totals.items()}
    for r in rows:
        r["typical_error_of_system"] = typical[r["system"]]
        r["page_error_is_typical"] = int(r["dominant_error"] == typical[r["system"]] and r["dominant_error"] != "")
    with open(out / "candidates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"written {out / 'candidates.csv'} ({len(rows)} rows)")
    for s in vlms:
        print(f"  {s}: most frequent error type over these pages: {typical[s] or '-'}")

    # contact sheets
    for s in vlms:
        cands = sorted(per_sys[s], key=lambda t: (-t[0], t[1]))
        # pages whose dominant error is the typical one of the model first, at equal score order
        cands = [c for c in cands if c[2]["dominant_error"] == typical[s]] + \
                [c for c in cands if c[2]["dominant_error"] != typical[s]]
        cands = cands[:args.top]
        if not cands:
            print(f"  {s}: no candidate page (presence recall >= {args.min_presence}, F1 <= {args.max_f1}, "
                  f"{args.tool} F1 >= {args.min_tool_f1})")
            continue
        fig, axes = plt.subplots(len(cands), 3, figsize=(5.4, 2.95 * len(cands)), squeeze=False)
        for row_axes, (score, pid, m, tm) in zip(axes, cands):
            gt_page = gt_pages[pid]
            image = page_image(cfg, gt_page)
            mapped, _ = map_gt_page(gt_page, labels_cfg, TARGET)
            W, H = gt_page.width, gt_page.height
            draw_panel(row_axes[0], image, W, H, f"GT  {pid}", [r.bbox for r in mapped.regions], gt=True, fs=6)
            for ax, sys_name, mm in ((row_axes[1], args.tool, tm), (row_axes[2], s, m)):
                _, pp = prepared(gt_page, preds[sys_name][pid], sys_name, labels_cfg, classes, cfg)
                boxes, ok, pcls = panel_data(pp, classes)
                title = f"{names.get(sys_name, sys_name)}  F1 {mm['f1']:.2f}"
                if sys_name == s:
                    title += f"\n{mm['dominant_error'] or '-'}" + (" (typical)" if mm["dominant_error"] == typical[s] else "")
                draw_panel(ax, image, W, H, title, boxes, ok, pcls, fs=6)
        fig.tight_layout(pad=0.4, h_pad=1.2)
        fig.savefig(out / f"candidates_{s}.png", dpi=110)
        plt.close(fig)
        print(f"written {out / f'candidates_{s}.png'} ({len(cands)} pages)")


if __name__ == "__main__":
    main()
