"""Dense Article Dataset (DAD): ground truth loading, statistics, and alignment with the PDFs.

DAD annotations are LabelMe JSON files, one per page image:
    dad/annotations/<doc_id>/<doc_id>-NN.json   (rectangles in pixels of the page image)
    dad/documents/<doc_id>/<doc_id>-NN.jpg      (page images rendered at 200 dpi)
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .schema import Page, Region, write_pages

PAGE_RE = re.compile(r"^(?P<doc>.+)-(?P<num>\d+)$")


def parse_page_name(stem: str) -> tuple[str, int]:
    m = PAGE_RE.match(stem)
    if not m:
        raise ValueError(f"unexpected DAD page name: {stem}")
    return m.group("doc"), int(m.group("num"))


def load_annotation(path: Path) -> Page:
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    doc_id, num = parse_page_name(path.stem)
    regions = []
    for i, s in enumerate(d.get("shapes", [])):
        if s.get("shape_type", "rectangle") != "rectangle":
            raise ValueError(f"{path}: unsupported shape type {s.get('shape_type')}")
        (xa, ya), (xb, yb) = s["points"][:2]
        box = [min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb)]
        regions.append(Region(labels=[s["label"]], bbox=[float(v) for v in box], rank=i))
    return Page(page_id=path.stem, doc_id=doc_id, page=num, width=float(d["imageWidth"]),
                height=float(d["imageHeight"]), regions=regions,
                meta={"image": d.get("imagePath")})


def iter_annotation_files(dad_root: str | Path):
    root = Path(dad_root) / "dad" / "annotations"
    if not root.exists():
        raise FileNotFoundError(f"DAD annotations not found in {root}")
    yield from sorted(root.glob("*/*.json"))


def build_ground_truth(dad_root: str | Path, out_path: str | Path) -> dict:
    """Convert all DAD annotations into the common JSONL format. Returns basic statistics."""
    pages = [load_annotation(p) for p in iter_annotation_files(dad_root)]
    # file suffixes are 0-based for some publishers (IEEE_...-0.json) and 1-based for others:
    # pages are renumbered from 1 within each article; the original stem is kept for the image
    first = {}
    for p in pages:
        first[p.doc_id] = min(first.get(p.doc_id, p.page), p.page)
    for p in pages:
        p.meta["stem"] = p.page_id
        p.page = p.page - first[p.doc_id] + 1
        p.page_id = f"{p.doc_id}-{p.page:02d}"
    pages.sort(key=lambda p: (p.doc_id, p.page))
    write_pages(out_path, pages)
    return stats(pages)


def stats(pages: list[Page]) -> dict:
    by_class = Counter()
    pages_with = Counter()
    sizes = Counter()
    zero_area = 0
    docs = set()
    for p in pages:
        docs.add(p.doc_id)
        sizes[(int(p.width), int(p.height))] += 1
        seen = set()
        for r in p.regions:
            by_class[r.label] += 1
            seen.add(r.label)
            x1, y1, x2, y2 = r.bbox
            if x2 <= x1 or y2 <= y1:
                zero_area += 1
        for c in seen:
            pages_with[c] += 1
    return {
        "articles": len(docs),
        "pages": len(pages),
        "regions": sum(by_class.values()),
        "classes": len(by_class),
        "regions_per_class": dict(by_class.most_common()),
        "pages_per_class": dict(pages_with.most_common()),
        "image_sizes": {f"{w}x{h}": n for (w, h), n in sizes.most_common(10)},
        "degenerate_boxes": zero_area,
        "empty_pages": sum(1 for p in pages if not p.regions),
    }


def class_position_profile(pages: list[Page], label: str) -> dict:
    """Vertical position of the regions of one class (to check, e.g., whether headers are annotated)."""
    tops = []
    for p in pages:
        for r in p.regions:
            if r.label == label:
                tops.append(r.bbox[1] / p.height)
    tops.sort()
    if not tops:
        return {"n": 0}
    q = lambda f: tops[min(len(tops) - 1, int(f * len(tops)))]
    return {"n": len(tops), "top_q05": q(0.05), "top_median": q(0.5), "top_q95": q(0.95)}


def check_alignment(gt_pages: list[Page], pdf_dir: str | Path, pdf_pattern: str,
                    tolerance: float = 0.01) -> dict:
    """Check that every DAD page has a PDF page with the same aspect ratio.

    The tools processed the PDFs, whereas the ground truth refers to the DAD page images:
    their predictions are rescaled with sx = image_width / pdf_width (and sy likewise),
    which is only correct if the PDF and the images are the same document and pages.
    """
    import pymupdf  # imported lazily: only needed here and in raster.py

    by_doc: dict[str, list[Page]] = defaultdict(list)
    for p in gt_pages:
        by_doc[p.doc_id].append(p)
    report = {"docs": 0, "missing_pdf": [], "page_count_mismatch": [], "aspect_mismatch": [],
              "scales": Counter()}
    for doc_id, pages in sorted(by_doc.items()):
        report["docs"] += 1
        from .names import resolve_pdf
        pdf_path = resolve_pdf(pdf_dir, pdf_pattern, doc_id)
        if pdf_path is None:
            report["missing_pdf"].append(doc_id)
            continue
        with pymupdf.open(pdf_path) as doc:
            n_pdf = doc.page_count
            max_gt = max(p.page for p in pages)
            if max_gt > n_pdf:
                report["page_count_mismatch"].append({"doc": doc_id, "pdf_pages": n_pdf, "dad_pages": max_gt})
            for p in pages:
                if p.page > n_pdf:
                    continue
                rect = doc[p.page - 1].rect
                ar_pdf = rect.width / rect.height
                ar_img = p.width / p.height
                if abs(ar_pdf - ar_img) / ar_img > tolerance:
                    report["aspect_mismatch"].append({"page": p.page_id, "pdf": round(ar_pdf, 4),
                                                      "image": round(ar_img, 4)})
                report["scales"][round(p.width / rect.width * 72, 1)] += 1  # effective dpi
    report["scales"] = {f"{k} dpi": v for k, v in report["scales"].most_common()}
    return report


def pdf_page_sizes(pdf_path: str | Path) -> list[tuple[float, float]]:
    """Page sizes in PDF points (after rotation), as used to rescale the tool outputs."""
    import pymupdf

    with pymupdf.open(pdf_path) as doc:
        return [(pg.rect.width, pg.rect.height) for pg in doc]
