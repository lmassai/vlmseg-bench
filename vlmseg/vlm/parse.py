"""Parsing and validation of VLM outputs.

The parsing is the only processing applied to the outputs of the models (paper, Section
"Prompting and output parsing"). Its rules are fixed and identical for all models:

1. Extraction (parse.mode = lenient): Markdown code fences are removed and, if the answer
   contains text around the JSON, the first balanced top-level JSON array is extracted.
   In strict mode the whole answer must be a JSON array.
2. Schema: every element must be an object with a string "label" and a "bbox" of four numbers.
   In lenient mode the field may also be called "bbox_2d", the name used by the Qwen models in
   their own grounding format (the coordinates are read in the same order, [x1, y1, x2, y2]).
   Labels are normalized for case, spaces, and hyphens, and must belong to the label set.
3. Geometry: x1 < x2, y1 < y2, and the box must lie inside the image (up to a tolerance).
4. Element policy: with drop_element, invalid elements are discarded and counted; with
   page_invalid, a single invalid element makes the whole page invalid.
5. Coordinates are rescaled from the frame of the image sent to the model (or from the
   0-1000 range) to the frame of the DAD page images. No other change is made.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from ..geometry import is_valid_box, scale_box
from ..labels import LabelSet, normalize_label
from ..schema import PAGE_INVALID, PAGE_OK, Region

FENCE_RE = re.compile(r"^\s*```(?:json|JSON)?\s*(.*?)\s*```\s*$", re.S)


@dataclass
class ParseResult:
    status: str
    regions: list[Region] = field(default_factory=list)
    diag: dict = field(default_factory=dict)


def _first_json_array(text: str) -> str | None:
    start = text.find("[")
    while start >= 0:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
        start = text.find("[", start + 1)
    return None


def extract_json(text: str, mode: str = "lenient") -> tuple[object | None, str]:
    """Return (parsed object, extraction level) with level in {strict, fenced, extracted, failed}."""
    raw = text.strip()
    try:
        return json.loads(raw), "strict"
    except json.JSONDecodeError:
        if mode == "strict":
            return None, "failed"
    m = FENCE_RE.match(raw)
    if m:
        try:
            return json.loads(m.group(1)), "fenced"
        except json.JSONDecodeError:
            pass
    # first balanced top-level array whose elements are objects (a bare bbox list is not accepted)
    pos = raw.find("[")
    while pos >= 0:
        arr = _first_json_array(raw[pos:])
        if arr is None:
            break
        try:
            obj = json.loads(arr)
            if isinstance(obj, list) and (not obj or isinstance(obj[0], dict)):
                return obj, "extracted"
        except json.JSONDecodeError:
            pass
        pos = raw.find("[", pos + 1)
    return None, "failed"


def parse_output(text: str, ls: LabelSet, sent_size: tuple[int, int], target_size: tuple[float, float],
                 coord_mode: str = "pixels", mode: str = "lenient", element_policy: str = "drop_element",
                 tolerance: float = 0.0) -> ParseResult:
    lookup = {normalize_label(c): c for c in ls.classes}
    obj, level = extract_json(text, mode)
    diag = {"extraction": level, "elements": 0, "bad_schema": 0, "bad_label": 0, "bad_geometry": 0}
    if obj is None:
        diag["reason"] = "unparsable"
        return ParseResult(PAGE_INVALID, [], diag)
    if isinstance(obj, dict):  # a single object or {"regions": [...]} is not the required schema
        diag["reason"] = "not_an_array"
        return ParseResult(PAGE_INVALID, [], diag)
    if not isinstance(obj, list):
        diag["reason"] = "not_an_array"
        return ParseResult(PAGE_INVALID, [], diag)

    sw, sh = sent_size
    tw, th = target_size
    if coord_mode == "pixels":
        fw, fh = float(sw), float(sh)
    else:
        fw, fh = 1000.0, 1000.0
    sx, sy = tw / fw, th / fh
    regions = []
    for i, el in enumerate(obj):
        diag["elements"] += 1
        if mode == "lenient" and isinstance(el, dict) and "bbox" not in el and "bbox_2d" in el:
            el = {**el, "bbox": el["bbox_2d"]}
            diag["field_bbox_2d"] = diag.get("field_bbox_2d", 0) + 1
        if not (isinstance(el, dict) and isinstance(el.get("label"), str) and isinstance(el.get("bbox"), list)
                and len(el["bbox"]) == 4 and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                                 for v in el["bbox"])):
            diag["bad_schema"] += 1
            continue
        label = lookup.get(normalize_label(el["label"]))
        if label is None:
            diag["bad_label"] += 1
            continue
        box = [float(v) for v in el["bbox"]]
        if coord_mode == "norm1000_yx":          # [y1, x1, y2, x2] -> [x1, y1, x2, y2]
            box = [box[1], box[0], box[3], box[2]]
        if not is_valid_box(box, fw, fh, tolerance):
            diag["bad_geometry"] += 1
            continue
        regions.append(Region(labels=[label], bbox=scale_box(box, sx, sy), rank=i, native=el["label"]))
    n_bad = diag["bad_schema"] + diag["bad_label"] + diag["bad_geometry"]
    if diag["elements"] > 0 and not regions:
        diag["reason"] = "no_valid_elements"
        return ParseResult(PAGE_INVALID, [], diag)
    if element_policy == "page_invalid" and n_bad > 0:
        diag["reason"] = "invalid_elements"
        return ParseResult(PAGE_INVALID, [], diag)
    return ParseResult(PAGE_OK, regions, diag)
