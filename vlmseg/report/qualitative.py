"""Qualitative figure (Fig. 3): ground truth, best tool, best VLM, and weakest VLM on one page."""
from __future__ import annotations

from pathlib import Path

from ..config import work_dir
from ..eval.matching import match_at, prepare_page
from ..labels import classes_covered, label_set, map_gt_page
from ..schema import Page, Region, read_pages
from . import figures


def _pick_page(gt_pages: list[Page], labels_cfg: dict, available: set[str]) -> Page:
    """First page with the largest number of distinct harmonized classes."""
    best, best_n = None, -1
    for p in gt_pages:
        if p.page != 1 or p.page_id not in available:
            continue
        mp, _ = map_gt_page(p, labels_cfg, "harmonized")
        n = len({r.label for r in mp.regions})
        if n > best_n:
            best, best_n = p, n
    return best


def make_qualitative(cfg: dict, labels_cfg: dict, rep_h: dict, out_path: str | Path) -> str | None:
    fam = cfg["report"]["family"]
    names = cfg["report"]["display_names"]
    tools = [s for s in rep_h if fam.get(s) == "tool"]
    vlms = [s for s in rep_h if fam.get(s) == "vlm"]
    if not tools or not vlms:
        return None
    chosen = [("Best tool", max(tools, key=lambda s: rep_h[s]["F1"])),
              ("Best VLM", max(vlms, key=lambda s: rep_h[s]["F1"])),
              ("Weakest VLM", min(vlms, key=lambda s: rep_h[s]["F1"]))]
    preds = {}
    for _, s in chosen:
        f = work_dir(cfg, "pred") / f"{s}__harmonized.jsonl"
        preds[s] = {p.page_id: p for p in read_pages(f)}
    gt_pages = list(read_pages(work_dir(cfg, "gt") / "dad.jsonl"))
    available = set.intersection(*({k for k, v in d.items() if v.status == "ok"} for d in preds.values()))
    wanted = cfg["report"].get("qualitative_page")
    gt = next((p for p in gt_pages if p.page_id == wanted), None) if wanted else _pick_page(gt_pages, labels_cfg, available)
    if gt is None:
        return None
    classes = label_set(labels_cfg, "harmonized").classes
    mapped, ignore = map_gt_page(gt, labels_cfg, "harmonized")
    panels = []
    for title, s in chosen:
        tool = s if s in labels_cfg["tools"] else None
        pp = prepare_page(mapped, preds[s][gt.page_id], ignore, classes, classes_covered(tool, labels_cfg, "harmonized"),
                          cfg["eval"]["ignore_overlap"])
        good = {r for r, _, _ in match_at(pp, 0.5)}
        page = Page(page_id=gt.page_id, doc_id=gt.doc_id, page=gt.page, width=gt.width, height=gt.height,
                    regions=[Region(labels=["x"], bbox=list(b)) for b in pp.pred_boxes])
        panels.append((f"{title} ({names.get(s, s)})", page, [i in good for i in range(len(pp.pred_boxes))]))
    image = None
    from ..names import resolve_pdf
    pdf = resolve_pdf(cfg["paths"]["pdf_dir"], cfg["paths"]["pdf_pattern"], gt.doc_id)
    if pdf is not None:
        from ..raster import load_page_image
        image = load_page_image("pdf", pdf_path=pdf, page=gt.page, dpi=cfg["dataset"].get("gt_dpi", 200)).convert("L")
    figures.qualitative(cfg, mapped, panels, out_path, image)
    return gt.page_id
