"""Ground truth and tool outputs from the authors' CSV exports.

All files share the columns
    File_name, layout_class, page, x, y, w, h, Publisher, Journal, Year, Area, Article_number_in_volume
and are keyed by the PDF file name (e.g. 0-07393762.pdf) and a 1-based page number.
Coordinate frames, checked on the files (see configs/default.yaml, section csv):
    ground truth  DAD page images, pixels at 200 dpi, x/y/w/h (identical to the DAD LabelMe boxes)
    MinerU        PDF points, x/y/w/h
    Textract      PDF points, x/y/w/h (one PAGE row per page)
    GROBID        PDF points, x/y/w/h, one row per line segment of a TEI element
    PP-Structure  pixels at 150 dpi, x1/y1/x2/y2 (the columns named w and h hold x2 and y2)
Everything is converted to the frame of the ground truth.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

from .labels import DROP, IGNORE
from .schema import PAGE_MISSING, Page, Region, page_id

COLUMNS = ["File_name", "layout_class", "page", "x", "y", "w", "h"]


def doc_id_of(file_name: str) -> str:
    return file_name[:-4] if file_name.lower().endswith(".pdf") else file_name


def _count_lines(path) -> int:
    n = 0
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            n += block.count(b"\n")
    return max(0, n - 1)


def iter_rows(path: str | Path, desc: str | None = None):
    from tqdm import tqdm

    total = _count_lines(path)
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        reader = csv.DictReader(f)
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        for r in tqdm(reader, total=total, desc=desc or Path(path).name, unit=" rows", mininterval=1.0):
            yield r


def to_box(r: dict, coords: str) -> list[float]:
    x, y, a, b = (float(r[k]) for k in ("x", "y", "w", "h"))
    if coords == "xywh":
        return [x, y, x + a, y + b]
    if coords == "xyxy":
        return [x, y, a, b]
    raise ValueError(f"unknown coordinate layout {coords}")


def frame_scale(spec: dict, gt_dpi: float) -> float:
    """Factor from the native frame of a source to the ground-truth frame (pixels at gt_dpi)."""
    unit = spec.get("unit", "pt")
    if unit == "pt":
        return gt_dpi / 72.0
    if unit == "px":
        return gt_dpi / float(spec["dpi"])
    raise ValueError(f"unknown unit {unit}")


def _pdf_sizes(pdf_dir, pdf_pattern, doc_id) -> list[tuple[float, float]] | None:
    from .names import resolve_pdf

    p = resolve_pdf(pdf_dir, pdf_pattern, doc_id)
    if p is None:
        return None
    import pymupdf
    with pymupdf.open(p) as doc:
        return [(pg.rect.width, pg.rect.height) for pg in doc]


# ----------------------------------------------------------------------------- ground truth
def gt_row_filter(exclude=None, keep_rows=None):
    """Predicate on the ground-truth rows implementing dataset.exclude_articles and
    dataset.keep_rows (names compared with name_key)."""
    from .names import name_key

    excluded = {name_key(n) for n in (exclude or [])}
    keep = {name_key(n): {k: str(v).strip() for k, v in cond.items()} for n, cond in (keep_rows or {}).items()}

    def norm(v):
        v = (v or "").strip()
        return v.split(".")[0] if v.replace(".", "", 1).isdigit() and v.endswith(".0") else v

    def ok(r: dict) -> bool:
        k = name_key(doc_id_of(r["File_name"]))
        if k in excluded:
            return False
        cond = keep.get(k)
        return cond is None or all(norm(r.get(c, "")) == norm(v) for c, v in cond.items())
    return ok


def load_gt_csv(path, labels_cfg: dict, gt_dpi: float = 200, pdf_dir=None, pdf_pattern="{doc_id}.pdf",
                coords: str = "xywh", exclude=None, keep_rows=None) -> tuple[list[Page], dict]:
    """Ground-truth pages from the CSV export of DAD. Labels are renamed to the DAD names with
    labels.yaml (gt_csv_labels); rows mapped to 'drop' (citation links) are discarded, and so are
    the rows left out by dataset.exclude_articles and dataset.keep_rows."""
    rename = labels_cfg["gt_csv_labels"]
    by_page: dict[tuple[str, int], list[Region]] = defaultdict(list)
    unknown, dropped, degenerate = Counter(), Counter(), 0
    keep = gt_row_filter(exclude, keep_rows)
    filtered = 0
    for r in iter_rows(path, "ground truth CSV"):
        if not keep(r):
            filtered += 1
            continue
        lab = r["layout_class"]
        if lab not in rename:
            unknown[lab] += 1
            continue
        tgt = rename[lab]
        if tgt == DROP:
            dropped[lab] += 1
            continue
        box = to_box(r, coords)
        if box[2] <= box[0] or box[3] <= box[1]:
            degenerate += 1
            continue
        key = (doc_id_of(r["File_name"]), int(r["page"]))
        by_page[key].append(Region(labels=[tgt], bbox=box, rank=len(by_page[key])))
    if unknown:
        raise KeyError(f"ground-truth labels not mapped in labels.yaml (gt_csv_labels): {dict(unknown)}")
    pages, size_source = [], Counter()
    sizes_cache: dict[str, list | None] = {}
    s = gt_dpi / 72.0
    from tqdm import tqdm
    for (doc, num), regions in tqdm(sorted(by_page.items()), desc="page sizes from the PDFs", unit=" pages",
                                    mininterval=1.0):
        if doc not in sizes_cache:
            sizes_cache[doc] = _pdf_sizes(pdf_dir, pdf_pattern, doc)
        sizes = sizes_cache[doc]
        if sizes and num <= len(sizes):
            w, h = sizes[num - 1][0] * s, sizes[num - 1][1] * s
            size_source["pdf"] += 1
        else:   # no PDF: smallest frame containing all the boxes (VLM runs need the PDFs anyway)
            w = max(r.bbox[2] for r in regions)
            h = max(r.bbox[3] for r in regions)
            size_source["estimated"] += 1
        pages.append(Page(page_id=page_id(doc, num), doc_id=doc, page=num, width=float(w), height=float(h),
                          regions=regions, meta={"file_name": doc + ".pdf", "size": "pdf" if sizes else "estimated"}))
    report = {"pages": len(pages), "articles": len({p.doc_id for p in pages}),
              "regions": sum(len(p.regions) for p in pages), "dropped_rows": dict(dropped),
              "rows_left_out_by_configuration": filtered,
              "degenerate_boxes": degenerate, "page_size_source": dict(size_source)}
    return pages, report


# ----------------------------------------------------------------------------- tools
def cluster_blocks(boxes: list[list[float]], gap: float, same_line_gap: float | None = None) -> list[list[float]]:
    """Transitive union of boxes of the same type that belong to one region.

    Two boxes are joined when they overlap horizontally and their vertical distance is at most
    `gap` (consecutive lines of a column), or, if same_line_gap is given, when they lie on the
    same line and their horizontal distance is at most same_line_gap (e.g. author names).
    Used for GROBID, whose coordinates are given per line segment.
    """
    groups = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        out: list[list[float]] = []
        for b in sorted(groups, key=lambda b: (b[1], b[0])):
            for g in out:
                x_overlap = min(g[2], b[2]) - max(g[0], b[0]) > 0
                v_gap = max(b[1] - g[3], g[1] - b[3])
                join = x_overlap and v_gap <= gap
                if not join and same_line_gap is not None:
                    y_overlap = min(g[3], b[3]) - max(g[1], b[1])
                    h_gap = max(b[0] - g[2], g[0] - b[2])
                    join = y_overlap > 0.5 * min(g[3] - g[1], b[3] - b[1]) and h_gap <= same_line_gap
                if join:
                    g[0], g[1], g[2], g[3] = min(g[0], b[0]), min(g[1], b[1]), max(g[2], b[2]), max(g[3], b[3])
                    changed = True
                    break
            else:
                out.append(b)
        groups = out
    return groups


def load_tool_csv(tool: str, spec: dict, gt_pages: list[Page], labels_cfg: dict,
                  gt_dpi: float = 200) -> tuple[list[Page], dict]:
    """Predictions of one tool, one Page per ground-truth page.

    Articles absent from the CSV are 'missing' (no output); pages of a present article without
    rows are empty but valid.
    """
    table = labels_cfg["tools_csv"][tool]
    scale = frame_scale(spec, gt_dpi)
    coords = spec.get("coords", "xywh")
    group = spec.get("group")
    gap_rel = float(spec.get("group_gap_rel", 0.6))
    same_line = set(spec.get("group_same_line", []))
    same_line_rel = float(spec.get("same_line_gap_rel", 3.0))
    from .names import name_key

    gt_keys = {(p.doc_id, p.page) for p in gt_pages}
    gt_by_name = {}
    for p in gt_pages:
        gt_by_name.setdefault(name_key(p.doc_id), p.doc_id)
    rows_by_page: dict[tuple[str, int], list] = defaultdict(list)
    docs_seen, unknown, dropped, outside = set(), Counter(), Counter(), 0
    from .names import approx_pairs

    csv_names = set()
    for r in iter_rows(spec["path"], f"{tool} CSV (names)"):
        csv_names.add(doc_id_of(r["File_name"]))
    matched = {n: gt_by_name[name_key(n)] for n in csv_names if name_key(n) in gt_by_name}
    approx = approx_pairs(sorted(csv_names - set(matched)),
                          sorted(set(gt_by_name.values()) - set(matched.values())))
    matched.update(approx)
    unmatched_names = set()
    for r in iter_rows(spec["path"], f"{tool} CSV"):
        lab = r["layout_class"]
        name = doc_id_of(r["File_name"])
        doc = matched.get(name)
        if doc is None:
            unmatched_names.add(r["File_name"])
            continue
        docs_seen.add(doc)
        if lab not in table:
            unknown[lab] += 1
            continue
        tgt = table[lab]
        labels = [tgt] if isinstance(tgt, str) else list(tgt)
        if any(l in (DROP, IGNORE) for l in labels):
            dropped[lab] += 1
            continue
        key = (doc, int(r["page"]))
        if key not in gt_keys:
            outside += 1
            continue
        box = [v * scale for v in to_box(r, coords)]
        rows_by_page[key].append((labels, box, lab))
    if unknown:
        raise KeyError(f"labels of {tool} not mapped in labels.yaml (tools_csv.{tool}): {dict(unknown)}")
    pages = []
    for gt in gt_pages:
        if gt.doc_id not in docs_seen:
            pages.append(Page(page_id=gt.page_id, doc_id=gt.doc_id, page=gt.page, width=gt.width,
                              height=gt.height, status=PAGE_MISSING))
            continue
        items = rows_by_page.get((gt.doc_id, gt.page), [])
        regions: list[Region] = []
        if group == "blocks":
            seen = set()
            by_label = defaultdict(list)
            for labels, box, native in items:
                k = (tuple(labels), tuple(round(v, 1) for v in box))
                if k in seen:          # GROBID repeats some coordinates (e.g. figure and figDesc)
                    continue
                seen.add(k)
                by_label[(tuple(labels), native)].append(box)
            for (labels, native), boxes in by_label.items():
                # thresholds relative to the line height of this element type on this page
                line_h = sorted(b[3] - b[1] for b in boxes)[len(boxes) // 2]
                slg = same_line_rel * line_h if native in same_line else None
                for b in cluster_blocks(boxes, gap_rel * line_h, slg):
                    regions.append(Region(labels=list(labels), bbox=b, rank=len(regions), native=native))
        else:
            for i, (labels, box, native) in enumerate(items):
                regions.append(Region(labels=labels, bbox=box, rank=i, native=native))
        pages.append(Page(page_id=gt.page_id, doc_id=gt.doc_id, page=gt.page, width=gt.width,
                          height=gt.height, regions=regions))
    report = {"tool": tool, "articles_in_csv": len(docs_seen),
              "csv_articles_not_in_ground_truth": sorted(unmatched_names),
              "names_matched_one_word_apart": approx,
              "articles_without_output": sorted({p.doc_id for p in pages if p.status == PAGE_MISSING}),
              "pages_missing": sum(p.status == PAGE_MISSING for p in pages),
              "rows_dropped": dict(dropped), "rows_on_pages_without_ground_truth": outside,
              "regions": sum(len(p.regions) for p in pages)}
    return pages, report


# ----------------------------------------------------------------------------- subheadings
def _box_key(x1, y1, x2, y2) -> tuple[int, int, int, int]:
    return (round(x1), round(y1), round(x2 - x1), round(y2 - y1))


def _lookup(m: dict, k: tuple, tol: int = 0):
    """m[k], allowing a difference of up to tol pixels in each of the four numbers of the key."""
    if k in m or not tol:
        return m.get(k)
    r = range(-tol, tol + 1)
    for a in r:
        for b in r:
            for c in r:
                for d in r:
                    v = m.get((k[0] + a, k[1] + b, k[2] + c, k[3] + d))
                    if v is not None:
                        return v
    return None


def _image_scale(image_width, page) -> float:
    """Scale of a DAD page image relative to the frame of the ground truth (1.0 for the images at
    the resolution of the ground truth, 1.5 for the few pages DAD annotated at 300 dpi instead of
    200), rounded to a multiple of 1/8; 1.0 when the page size is not known from the PDF."""
    if not image_width or page.meta.get("size") != "pdf" or page.width <= 0:
        return 1.0
    r = image_width / page.width
    snapped = round(r * 8) / 8
    return snapped if snapped > 0 and abs(r / snapped - 1) < 0.03 else 1.0


def restore_subheadings(pages: list[Page], dad_root) -> dict:
    """Recover DAD's distinction between section_heading and subheading, which the CSV export
    merges into section_title, from the DAD LabelMe files (whose boxes are identical).

    Each CSV article is matched to its DAD folder through the boxes of its first page; pages are
    aligned by order (the DAD file suffixes start at 0 or 1 depending on the publisher); an article
    whose first page does not match is looked for through the boxes of all its pages. On the few
    pages that DAD annotated on images of another resolution (300 dpi instead of 200), and on the
    pages whose PDF is taller at the top than the page DAD annotated (a banner added to page 1), the
    DAD boxes are also brought to the frame of the ground truth, so that the pages match whether or
    not the CSV was corrected with scripts/fix_page_resolution.py and scripts/fix_page_offset.py.
    """
    import json
    import re

    from tqdm import tqdm

    root = Path(dad_root) / "dad" / "annotations"
    if not root.exists():
        raise FileNotFoundError(f"DAD annotations not found in {root}: set paths.dad_root, or use "
                                f"dataset.subheadings: merge")
    dad_pages: dict[str, list[dict]] = {}
    dad_shapes: dict[str, list[tuple]] = {}         # per article: (image width, height, [(box, label)]) per page
    by_box_all: dict[tuple, set[str]] = defaultdict(set)     # boxes of every page -> DAD articles
    by_box: dict[tuple, set[str]] = defaultdict(set)
    unreadable: list[str] = []
    for d in tqdm(sorted(p for p in root.iterdir() if p.is_dir()), desc="DAD annotation files", unit=" articles"):
        files = [f for f in d.glob("*.json") if re.search(r"-(\d+)$", f.stem)]
        files.sort(key=lambda f: int(re.search(r"-(\d+)$", f.stem).group(1)))
        maps, shapes = [], []
        for f in files:
            try:
                js = json.loads(f.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                unreadable.append(str(f))
                js = {}
            m, boxes = {}, []
            for s in js.get("shapes", []):
                (xa, ya), (xb, yb) = s["points"][:2]
                b = (min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb))
                m[_box_key(*b)] = s["label"]
                boxes.append((b, s["label"]))
            maps.append(m)
            shapes.append((js.get("imageWidth"), js.get("imageHeight"), boxes))
            for k in m:
                by_box_all[k].add(d.name)
        if maps:
            dad_pages[d.name] = maps
            dad_shapes[d.name] = shapes
            for k in maps[0]:
                by_box[k].add(d.name)
    by_doc = defaultdict(list)
    for p in pages:
        by_doc[p.doc_id].append(p)
    rep = {"articles": len(by_doc), "articles_matched": 0, "articles_unmatched": [], "unreadable_files": len(unreadable),
           "section_titles": 0, "subheadings": 0, "unresolved": 0, "pages_at_another_resolution": 0,
           "pages_taller_than_dad": 0, "articles_matched_on_other_pages": 0, "csv_to_dad": {}}
    for doc, plist in by_doc.items():
        plist.sort(key=lambda p: p.page)
        first = [r for r in plist[0].regions] if plist[0].page == 1 else []
        votes = Counter()
        for r in first:
            for d in by_box.get(_box_key(*r.bbox), ()):
                votes[d] += 1
        if not votes or votes.most_common(1)[0][1] < max(1, len(first) // 2):
            # first page not found (e.g. moved by a banner): vote with the boxes of all the pages
            allr = [r for p in plist for r in p.regions]
            votes = Counter(d for r in allr for d in by_box_all.get(_box_key(*r.bbox), ()))
            top = votes.most_common(2)
            if not top or top[0][1] < max(1, len(allr) // 4) or (len(top) > 1 and top[1][1] * 2 > top[0][1]):
                rep["articles_unmatched"].append(doc)
                continue
            rep["articles_matched_on_other_pages"] += 1
        dad_doc = votes.most_common(1)[0][0]
        rep["articles_matched"] += 1
        rep["csv_to_dad"][doc] = dad_doc
        maps = dad_pages[dad_doc]
        for p in plist:
            m = maps[p.page - 1] if p.page - 1 < len(maps) else {}
            scaled, tol = {}, 0
            if p.page - 1 < len(maps):
                width, height, boxes = dad_shapes[dad_doc][p.page - 1]
                f = _image_scale(width, p)
                dy = 0.0
                if height and p.meta.get("size") == "pdf" and p.height / (height / f) - 1 > 0.01:
                    dy = p.height - height / f          # PDF page taller at the top than the DAD page
                    rep["pages_taller_than_dad"] += 1
                if f != 1.0:
                    rep["pages_at_another_resolution"] += 1
                if f != 1.0 or dy:
                    scaled = {_box_key(b[0] / f, b[1] / f + dy, b[2] / f, b[3] / f + dy): lab for b, lab in boxes}
                    tol = 1
            for r in p.regions:
                if r.labels[0] != "section_heading":
                    continue
                rep["section_titles"] += 1
                k = _box_key(*r.bbox)
                lab = m.get(k) or _lookup(scaled, k, tol)
                if lab == "subheading":
                    r.labels = ["subheading"]
                    rep["subheadings"] += 1
                elif lab != "section_heading":
                    rep["unresolved"] += 1
    return rep
