"""Common representation of pages and regions.

Every system (ground truth, dedicated tools, VLMs) is converted to a JSONL file with one
line per page. Coordinates are always [x1, y1, x2, y2] in the pixel frame of the DAD page
images, so that no further conversion is needed at evaluation time.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

PAGE_OK = "ok"            # output available and valid
PAGE_INVALID = "invalid"  # output produced but not usable (unparsable, wrong schema, ...)
PAGE_MISSING = "missing"  # the system produced no output for the page (crash, timeout, absent file)


@dataclass
class Region:
    labels: list[str]                 # one label, or several when the native label is ambiguous
    bbox: list[float]                 # [x1, y1, x2, y2] in the DAD image frame
    score: float | None = None        # confidence, when the system provides one
    rank: int | None = None           # position in the system output
    native: str | None = None         # native label, before harmonization

    @property
    def label(self) -> str:
        return self.labels[0]

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: v for k, v in d.items() if v is not None}

    @staticmethod
    def from_dict(d: dict) -> "Region":
        labels = d.get("labels") or [d["label"]]
        return Region(labels=list(labels), bbox=[float(v) for v in d["bbox"]], score=d.get("score"),
                      rank=d.get("rank"), native=d.get("native"))


@dataclass
class Page:
    page_id: str                      # e.g. SPR_HS_LTA_2019_11-01
    doc_id: str                       # e.g. SPR_HS_LTA_2019_11
    page: int                         # 1-based page number
    width: float                      # width of the DAD image frame (pixels)
    height: float
    regions: list[Region] = field(default_factory=list)
    status: str = PAGE_OK
    time_s: float | None = None       # processing time for this page, when measured
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "page_id": self.page_id, "doc_id": self.doc_id, "page": self.page,
            "width": self.width, "height": self.height, "status": self.status,
            "time_s": self.time_s, "meta": self.meta,
            "regions": [r.to_dict() for r in self.regions],
        }

    @staticmethod
    def from_dict(d: dict) -> "Page":
        return Page(page_id=d["page_id"], doc_id=d["doc_id"], page=int(d["page"]),
                    width=float(d["width"]), height=float(d["height"]),
                    regions=[Region.from_dict(r) for r in d.get("regions", [])],
                    status=d.get("status", PAGE_OK), time_s=d.get("time_s"), meta=d.get("meta") or {})


def page_id(doc_id: str, page: int) -> str:
    """DAD naming convention: two-digit, 1-based page numbers."""
    return f"{doc_id}-{page:02d}"


def write_pages(path: str | Path, pages: Iterable[Page]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for p in pages:
            f.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_pages(path: str | Path) -> Iterator[Page]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield Page.from_dict(json.loads(line))


def pages_by_id(path: str | Path) -> dict[str, Page]:
    return {p.page_id: p for p in read_pages(path)}
