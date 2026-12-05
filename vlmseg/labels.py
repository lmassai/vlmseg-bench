"""Label sets and harmonization."""
from __future__ import annotations

from dataclasses import dataclass

from .schema import Page, Region

IGNORE = "ignore"
DROP = "drop"


@dataclass
class LabelSet:
    name: str
    classes: list[str]                # ordered class names
    definitions: dict[str, str]

    def __contains__(self, item: str) -> bool:
        return item in self.definitions


def label_set(labels_cfg: dict, name: str) -> LabelSet:
    defs = labels_cfg[name]
    return LabelSet(name=name, classes=list(defs.keys()), definitions=dict(defs))


def _targets(value) -> list[str]:
    if value is None:
        return [DROP]
    if isinstance(value, str):
        return [value]
    return list(value)


def map_gt_page(page: Page, labels_cfg: dict, target: str) -> tuple[Page, list[list[float]]]:
    """Map a DAD ground-truth page onto a label set.

    Returns the mapped page and the list of ignore areas (DAD regions without a counterpart).
    For target == "dad" the page is returned unchanged and there are no ignore areas.
    """
    merge = labels_cfg.get("dad_label_merge") or {}
    if target == "dad":
        if not merge:
            return page, []
        regions = [Region(labels=[merge.get(r.labels[0], r.labels[0])], bbox=list(r.bbox), rank=r.rank,
                          native=r.labels[0]) for r in page.regions]
        return Page(page_id=page.page_id, doc_id=page.doc_id, page=page.page, width=page.width,
                    height=page.height, regions=regions, status=page.status, meta=dict(page.meta)), []
    mapping = labels_cfg["dad_to_harmonized"]
    kept, ignore = [], []
    for r in page.regions:
        dad_label = merge.get(r.labels[0], r.labels[0])
        tgt = mapping.get(dad_label)
        if tgt is None:
            raise KeyError(f"DAD label '{dad_label}' is not mapped in labels.yaml (dad_to_harmonized)")
        if tgt == IGNORE:
            ignore.append(list(r.bbox))
        elif tgt != DROP:
            kept.append(Region(labels=[tgt], bbox=list(r.bbox), native=dad_label))
    out = Page(page_id=page.page_id, doc_id=page.doc_id, page=page.page, width=page.width,
               height=page.height, regions=kept, status=page.status, meta=dict(page.meta))
    return out, ignore


def map_native_label(native: str, tool: str, labels_cfg: dict) -> list[str]:
    """Map a native label of a dedicated tool. Unknown labels raise, so that no class is lost silently."""
    table = labels_cfg["tools"][tool]
    if native not in table:
        raise KeyError(f"native label '{native}' of {tool} is not mapped in labels.yaml (tools.{tool})")
    return _targets(table[native])


def classes_covered(tool: str | None, labels_cfg: dict, target: str) -> list[str]:
    """Harmonized classes that a system can produce. VLMs (tool=None) cover the whole label set."""
    ls = label_set(labels_cfg, target)
    if tool is None or target == "dad":
        return ls.classes
    produced: set[str] = set()
    for v in labels_cfg["tools"][tool].values():
        for t in _targets(v):
            if t not in (IGNORE, DROP):
                produced.add(t)
    return [c for c in ls.classes if c in produced]


def normalize_label(text: str) -> str:
    """Normalization applied to labels written by the VLMs (case, spaces, hyphens)."""
    return text.strip().lower().replace("-", "_").replace(" ", "_")
