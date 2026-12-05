"""Prompt of Listing 1. The same template is used for every model."""
from __future__ import annotations

from ..labels import LabelSet

TEMPLATE = """You are a document layout analysis system. You are given the image of one
page of a scientific article, {W} pixels wide and {H} pixels high.

Detect every region of the page that belongs to one of the following classes:
{CLASSES}

Rules:
- Enclose each region in a single rectangle that tightly contains it.
- Annotate each region exactly once, with exactly one class.
- Do not annotate content that belongs to none of the classes.
- {COORDS}

Return ONLY a JSON array, with no other text, in the form
[{{"label": "{EXAMPLE}", "bbox": {BBOX}}}, ...]
If no region is found, return []."""

COORDS_PIXELS = ("Give coordinates as integer pixels [x1, y1, x2, y2], with the origin in\n"
                 "  the top-left corner, x1 < x2 <= {W}, and y1 < y2 <= {H}.")
COORDS_NORM = ("Give coordinates as integers [x1, y1, x2, y2] normalized to the range 0-1000,\n"
               "  with the origin in the top-left corner, x1 < x2 and y1 < y2.")
# Gemma 4 is documented to detect objects as box_2d = [y_min, x_min, y_max, x_max] normalized to 0-1000
COORDS_NORM_YX = ("Give coordinates as integers [y1, x1, y2, x2] normalized to the range 0-1000,\n"
                  "  with the origin in the top-left corner, y1 < y2 and x1 < x2.")
COORDS = {"pixels": (COORDS_PIXELS, "[x1, y1, x2, y2]"), "norm1000": (COORDS_NORM, "[x1, y1, x2, y2]"),
          "norm1000_yx": (COORDS_NORM_YX, "[y1, x1, y2, x2]")}


def build_prompt(ls: LabelSet, width: int, height: int, coord_mode: str = "pixels") -> str:
    pad = max(len(c) for c in ls.classes) + 2
    classes = "\n".join(f"  {c.ljust(pad)} {ls.definitions[c]}" for c in ls.classes)
    if coord_mode not in COORDS:
        raise ValueError(f"unknown coordinate format {coord_mode!r}: use one of {', '.join(COORDS)}")
    coords, bbox = COORDS[coord_mode]
    return TEMPLATE.format(W=width, H=height, CLASSES=classes,
                           COORDS=coords.format(W=width, H=height), EXAMPLE=ls.classes[0], BBOX=bbox)


def output_schema(ls: LabelSet) -> dict:
    """JSON schema for Ollama structured outputs (used only if vlm.structured_output is true)."""
    return {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "label": {"type": "string", "enum": ls.classes},
                "bbox": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
            },
            "required": ["label", "bbox"],
        },
    }
