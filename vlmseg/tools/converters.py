"""Converters of the dedicated tools' native outputs into the common format (DAD image frame).

Each converter reads the outputs of one article and returns {page_id: Page}. The native labels
are mapped with labels.yaml (an unmapped label raises an error, so that no class is lost
silently). Coordinates are rescaled to the frame of the DAD page images:
    sx = image_width / native_width,  sy = image_height / native_height,
where the native frame is the PDF page (points) for MinerU and GROBID, the normalized page
for Textract, and the rendered image for PP-Structure.

TODO(authors): the expected file layouts are documented in each function; check them with
`python -m vlmseg inspect-tool <tool> <file>` on one output and adapt the patterns if needed.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from lxml import etree

from ..labels import DROP, IGNORE, map_native_label
from ..schema import PAGE_MISSING, Page, page_id
from .common import build_index, column_groups, empty_page, line_groups, scaled_region


def _keep(labels: list[str]) -> bool:
    return not any(l in (DROP, IGNORE) for l in labels)


# ----------------------------------------------------------------------------- MinerU
def convert_mineru(files: list[Path], gt_pages: dict[int, Page], labels_cfg: dict, **_) -> dict[str, Page]:
    """MinerU *_middle.json: pdf_info[i] = {page_idx, page_size [w, h] (points), para_blocks,
    discarded_blocks}. Image and table blocks contain sub-blocks (image_body, image_caption, ...)."""
    files = [f for f in files if f.name.endswith("middle.json")]
    if not files:
        return {}
    data = json.loads(files[0].read_text(encoding="utf-8"))
    out = {}
    for info in data["pdf_info"]:
        num = int(info["page_idx"]) + 1
        gt = gt_pages.get(num)
        if gt is None:
            continue
        pw, ph = info["page_size"]
        sx, sy = gt.width / pw, gt.height / ph
        page = empty_page(gt)
        rank = 0
        for blk in info.get("para_blocks", []):
            subs = blk.get("blocks") if blk.get("type") in ("image", "table") and blk.get("blocks") else [blk]
            for b in subs:
                labels = map_native_label(b["type"], "mineru", labels_cfg)
                if _keep(labels):
                    page.regions.append(scaled_region(labels, b["bbox"], sx, sy, rank=rank, native=b["type"]))
                rank += 1
        out[gt.page_id] = page
    return out


# ----------------------------------------------------------------------------- PP-Structure
def convert_ppstructure(files: list[Path], gt_pages: dict[int, Page], labels_cfg: dict,
                        input_dpi: float | None = None, **_) -> dict[str, Page]:
    """Two layouts are accepted:
    * PP-StructureV3 (PaddleOCR 3.x): one <name>_<page>_res.json per page with page_index,
      width/height and layout_det_res.boxes = [{label, score, coordinate}];
    * PP-Structure v2 (PaddleOCR 2.x): res_<page>.txt with one JSON object per line
      {type, bbox, img_idx}; the page size is not stored, so input_dpi must be given.
    """
    out = {}
    v3 = [f for f in files if f.name.endswith("res.json")]
    if v3:
        for f in v3:
            d = json.loads(f.read_text(encoding="utf-8"))
            num = int(d.get("page_index") or 0) + 1
            gt = gt_pages.get(num)
            if gt is None:
                continue
            w, h = d.get("width"), d.get("height")
            if not (w and h):
                if not input_dpi:
                    raise ValueError(f"{f}: page size missing; set tools.ppstructure_input_dpi")
                w, h = gt.width / 200 * input_dpi, gt.height / 200 * input_dpi
            sx, sy = gt.width / w, gt.height / h
            page = empty_page(gt)
            for i, b in enumerate(d["layout_det_res"]["boxes"]):
                labels = map_native_label(b["label"], "ppstructure", labels_cfg)
                if _keep(labels):
                    page.regions.append(scaled_region(labels, b["coordinate"], sx, sy, score=b.get("score"),
                                                      rank=i, native=b["label"]))
            out[gt.page_id] = page
        return out
    v2 = [f for f in files if f.suffix == ".txt"]
    if v2:
        if not input_dpi:
            raise ValueError("PP-Structure v2 outputs do not store the page size: set tools.ppstructure_input_dpi")
        s = 200 / input_dpi  # DAD images are 200 dpi
        regions = defaultdict(list)
        for f in v2:
            for k, line in enumerate(f.read_text(encoding="utf-8").splitlines()):
                if line.strip():
                    d = json.loads(line)
                    regions[int(d.get("img_idx", 0)) + 1].append((k, d))
        for num, items in regions.items():
            gt = gt_pages.get(num)
            if gt is None:
                continue
            page = empty_page(gt)
            for k, d in items:
                labels = map_native_label(d["type"], "ppstructure", labels_cfg)
                if _keep(labels):
                    page.regions.append(scaled_region(labels, d["bbox"], s, s, score=d.get("score"), rank=k,
                                                      native=d["type"]))
            out[gt.page_id] = page
    return out


# ----------------------------------------------------------------------------- Textract
def _textract_blocks(obj) -> list[dict]:
    """All Textract blocks in a JSON document, wherever they are nested (a single response,
    a list of paginated responses, or a post-processed file that keeps the block objects)."""
    out = []
    stack = [obj]
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            if "BlockType" in x:
                out.append(x)
            else:
                stack.extend(x.values())
        elif isinstance(x, list):
            stack.extend(reversed(x))
    return out


def _textract_box(b: dict):
    bb = (b.get("Geometry") or {}).get("BoundingBox") or b.get("BoundingBox") or b
    try:
        left, top, w, h = (float(bb[k]) for k in ("Left", "Top", "Width", "Height"))
    except (KeyError, TypeError, ValueError):
        return None
    return [left, top, left + w, top + h]


def convert_textract(files: list[Path], gt_pages: dict[int, Page], labels_cfg: dict, **_) -> dict[str, Page]:
    """Textract JSON (AnalyzeDocument / GetDocumentAnalysis, one or several files per article),
    with LAYOUT_* blocks; BoundingBox is normalized to the page (Left, Top, Width, Height)."""
    blocks = []
    for f in sorted(files):
        if f.suffix.lower() != ".json":
            continue
        blocks += _textract_blocks(json.loads(f.read_text(encoding="utf-8")))
    if not blocks:
        return {}
    out = {gt.page_id: empty_page(gt) for gt in gt_pages.values()}
    rank = defaultdict(int)
    for b in blocks:
        bt = str(b.get("BlockType", ""))
        if not bt.startswith("LAYOUT_"):
            continue
        num = int(b.get("Page", 1))
        gt = gt_pages.get(num)
        box = _textract_box(b)
        if gt is None or box is None:
            continue
        labels = map_native_label(bt, "textract", labels_cfg)
        if _keep(labels):
            conf = b.get("Confidence")
            out[gt.page_id].regions.append(scaled_region(labels, box, gt.width, gt.height,
                                                         score=float(conf) / 100 if conf is not None else None,
                                                         rank=rank[num], native=bt))
        rank[num] += 1
    return out


# ----------------------------------------------------------------------------- GROBID
TEI = "{http://www.tei-c.org/ns/1.0}"


def _coords(el) -> list[tuple[int, list[float]]]:
    """All (page, [x1, y1, x2, y2]) boxes of an element and of its descendants."""
    out = []
    for node in el.iter():
        c = node.get("coords")
        if not c:
            continue
        for part in c.split(";"):
            vals = part.split(",")
            if len(vals) != 5:
                continue
            p, x, y, w, h = (float(v) for v in vals)
            out.append((int(p), [x, y, x + w, y + h]))
    return out


def _grobid_targets(root):
    """(native key, element, grouping) for the TEI elements that are evaluated."""
    hdr = root.find(f"{TEI}teiHeader")
    body = root.find(f".//{TEI}text/{TEI}body")
    back = root.find(f".//{TEI}text/{TEI}back")
    if hdr is not None:
        for el in hdr.iterfind(f".//{TEI}titleStmt/{TEI}title"):
            yield "titleStmt/title", el, "column"
        for el in hdr.iterfind(f".//{TEI}sourceDesc//{TEI}author/{TEI}persName"):
            yield "persName", el, "line"
        for el in hdr.iterfind(f".//{TEI}sourceDesc//{TEI}author/{TEI}affiliation"):
            yield "affiliation", el, "column"
        for el in hdr.iterfind(f".//{TEI}profileDesc/{TEI}abstract"):
            yield "abstract/p", el, "column"
    if body is not None:
        for el in body.iter(f"{TEI}head"):
            if el.getparent().tag != f"{TEI}figure":
                yield "head", el, "column"
        for el in body.iter(f"{TEI}p"):
            if el.getparent().tag != f"{TEI}figure":
                yield "body/p", el, "column"
        for el in body.iter(f"{TEI}formula"):
            yield "formula", el, "column"
    for scope in (body, back):
        if scope is None:
            continue
        for el in scope.iter(f"{TEI}figure"):
            key = "figure[@type=table]" if el.get("type") == "table" else "figure"
            yield key, el, "self"
            for d in el.iter(f"{TEI}figDesc"):
                yield "figDesc", d, "column"
    if back is not None:
        for el in back.iter(f"{TEI}biblStruct"):
            yield "biblStruct", el, "column"


def convert_grobid(files: list[Path], gt_pages: dict[int, Page], labels_cfg: dict,
                   pdf_sizes: list[tuple[float, float]] | None = None, **_) -> dict[str, Page]:
    """GROBID TEI XML produced with teiCoordinates (coords="page,x,y,w,h;..." in PDF points,
    origin top-left). Page sizes are read from <facsimile><surface> or from the PDF."""
    files = [f for f in files if f.suffix == ".xml"]
    if not files:
        return {}
    tree = etree.parse(str(files[0]))
    root_el = tree.getroot()
    sizes = {}
    for s in root_el.iter(f"{TEI}surface"):
        sizes[int(s.get("n"))] = (float(s.get("lrx")) - float(s.get("ulx", 0)),
                                  float(s.get("lry")) - float(s.get("uly", 0)))
    if not sizes and pdf_sizes:
        sizes = {i + 1: wh for i, wh in enumerate(pdf_sizes)}
    if not any(n.get("coords") for n in root_el.iter()):
        raise ValueError(f"{files[0]}: no coordinates; GROBID must be run with teiCoordinates")
    out = {gt.page_id: empty_page(gt) for gt in gt_pages.values()}
    rank = defaultdict(int)
    # one unit per element, except for "line" grouping (authors): all elements of the same key
    # are pooled, so that authors written on the same line form one region, as in DAD
    units = []
    pooled: dict[str, list] = defaultdict(list)
    for key, el, grouping in _grobid_targets(root_el):
        if grouping == "line":
            pooled[key] += _coords(el)
        else:
            units.append((key, _coords(el), grouping))
    units += [(key, coords, "line") for key, coords in pooled.items()]
    for key, coords, grouping in units:
        labels = map_native_label(key, "grobid", labels_cfg)
        if not _keep(labels):
            continue
        by_page = defaultdict(list)
        for p, box in coords:
            by_page[p].append(box)
        for p, boxes in by_page.items():
            gt = gt_pages.get(p)
            if gt is None or p not in sizes:
                continue
            pw, ph = sizes[p]
            sx, sy = gt.width / pw, gt.height / ph
            if grouping == "line":
                groups = line_groups(boxes)
            elif grouping == "self":
                groups = column_groups(boxes, y_gap=1e9)
            else:
                groups = column_groups(boxes)
            for g in groups:
                out[gt.page_id].regions.append(scaled_region(labels, g, sx, sy, rank=rank[p], native=key))
                rank[p] += 1
    return out


CONVERTERS = {"mineru": convert_mineru, "ppstructure": convert_ppstructure,
              "textract": convert_textract, "grobid": convert_grobid}
PATTERNS = {"mineru": ["*{doc_id}*middle.json"],
            "ppstructure": ["*{doc_id}*res.json", "*{doc_id}*/res_*.txt"],
            "textract": ["*{doc_id}*.json"],
            "grobid": ["*{doc_id}*.xml"]}


def convert_tool(tool: str, root, gt_pages: list[Page], labels_cfg: dict, pdf_dir=None, pdf_pattern=None,
                 input_dpi=None) -> tuple[list[Page], dict]:
    """Convert the outputs of one tool for all the articles of the ground truth."""
    from ..dad import pdf_page_sizes

    by_doc = defaultdict(dict)
    for p in gt_pages:
        by_doc[p.doc_id][p.page] = p
    index = build_index(root, PATTERNS[tool], list(by_doc))
    pages, report = [], {"articles": 0, "articles_without_output": [], "errors": {},
                         "files_indexed": sum(len(v) for v in index.values())}
    for doc_id, gpages in sorted(by_doc.items()):
        report["articles"] += 1
        sizes = None
        if tool == "grobid" and pdf_dir:
            from ..names import resolve_pdf
            pdf = resolve_pdf(pdf_dir, pdf_pattern, doc_id)
            sizes = pdf_page_sizes(pdf) if pdf is not None else None
        try:
            conv = CONVERTERS[tool](index.get(doc_id, []), gpages, labels_cfg, pdf_sizes=sizes, input_dpi=input_dpi)
        except Exception as e:  # keep going, but report: a converter error must not hide pages
            report["errors"][doc_id] = f"{type(e).__name__}: {e}"
            conv = {}
        if not conv:
            report["articles_without_output"].append(doc_id)
        for num, gt in sorted(gpages.items()):
            pages.append(conv.get(gt.page_id) or empty_page(gt, PAGE_MISSING))
    report["pages_missing"] = sum(1 for p in pages if p.status == PAGE_MISSING)
    return pages, report


def inspect_file(path: str | Path, max_items: int = 3) -> str:
    """Short structural summary of a native output file, to adapt the converters."""
    path = Path(path)
    if path.suffix == ".xml":
        tree = etree.parse(str(path))
        tags = defaultdict(int)
        with_coords = defaultdict(int)
        for n in tree.getroot().iter():
            if not isinstance(n.tag, str):
                continue
            t = n.tag.replace(TEI, "")
            tags[t] += 1
            if n.get("coords"):
                with_coords[t] += 1
        return json.dumps({"tags": dict(tags), "with_coords": dict(with_coords)}, indent=1)
    text = path.read_text(encoding="utf-8")
    try:
        d = json.loads(text)
    except json.JSONDecodeError:
        lines = [json.loads(l) for l in text.splitlines()[:max_items] if l.strip()]
        return json.dumps(lines, indent=1)[:3000]

    def shape(x, depth=0):
        if depth > 4:
            return "..."
        if isinstance(x, dict):
            return {k: shape(v, depth + 1) for k, v in list(x.items())[:25]}
        if isinstance(x, list):
            return [shape(v, depth + 1) for v in x[:max_items]] + ([f"... ({len(x)} items)"] if len(x) > max_items else [])
        return type(x).__name__ if not isinstance(x, (int, float, str)) or isinstance(x, bool) else x
    return json.dumps(shape(d), indent=1)[:5000]
