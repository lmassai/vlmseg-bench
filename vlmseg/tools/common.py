"""Helpers shared by the converters of the dedicated tools."""
from __future__ import annotations

from pathlib import Path

from ..schema import Page, Region


def build_index(root: str | Path, patterns: list[str], doc_ids: list[str]) -> dict[str, list[Path]]:
    """Assign every output file of a tool to a DAD article.

    Names are compared through name_key, which ignores repeated spaces, punctuation, case, and
    Unicode forms. A file belongs to the article whose name equals the file name or, failing that,
    to the longest article name that occurs in its path as whole tokens, so that, e.g.,
    SPR_HS_LTA_2019_11 is not taken for SPR_HS_LTA_2019_1.
    """
    from ..names import approx_pairs, find_key, name_key

    root = Path(root)
    files: set[Path] = set()
    for pat in patterns:
        files.update(root.rglob(pat.format(doc_id="*")))
    keys = {}
    for d in doc_ids:
        keys.setdefault(name_key(d), d)
    ordered = sorted(keys, key=len, reverse=True)
    index: dict[str, list[Path]] = {}
    leftover = []
    for f in sorted(files):
        fk = name_key(f.name)
        if fk in keys:
            index.setdefault(keys[fk], []).append(f)
            continue
        rel = name_key(str(f.relative_to(root)))
        for k in ordered:
            if find_key(rel, k):
                index.setdefault(keys[k], []).append(f)
                break
        else:
            leftover.append(f)
    # "X (2).json" is a second copy of X, not a part of X: when X.json exists, the copy is not
    # given to X (it belongs to an article "X (2)", if any, otherwise to none)
    for d, fs in list(index.items()):
        dk = name_key(d)
        if any(name_key(f.name) == dk for f in fs):
            copies = [f for f in fs if name_key(f.name).startswith(dk + " ")
                      and name_key(f.name)[len(dk) + 1:].isdigit()]
            if copies:
                leftover.extend(copies)
                index[d] = [f for f in fs if f not in copies]
    # last resort: a file whose name is one word apart from an article without files
    by_name = {f.name: f for f in leftover}
    for fname, d in approx_pairs(sorted(by_name), sorted(set(keys.values()) - set(index))).items():
        index.setdefault(d, []).append(by_name[fname])
    return index


def empty_page(gt: Page, status: str = "ok") -> Page:
    return Page(page_id=gt.page_id, doc_id=gt.doc_id, page=gt.page, width=gt.width, height=gt.height,
                status=status)


def scaled_region(labels: list[str], box, sx: float, sy: float, score=None, rank=None, native=None) -> Region:
    x1, y1, x2, y2 = (float(v) for v in box)
    return Region(labels=labels, bbox=[min(x1, x2) * sx, min(y1, y2) * sy, max(x1, x2) * sx, max(y1, y2) * sy],
                  score=score, rank=rank, native=native)


def column_groups(boxes: list[list[float]], y_gap: float = 30.0) -> list[list[float]]:
    """Union of boxes, split into groups that do not overlap horizontally (e.g., two columns)
    or that are separated vertically by more than y_gap (in the units of the boxes)."""
    groups: list[list[float]] = []
    for b in sorted(boxes, key=lambda b: (b[1], b[0])):
        for g in groups:
            x_overlap = min(g[2], b[2]) - max(g[0], b[0]) > 0
            close = b[1] - g[3] <= y_gap
            if x_overlap and close:
                g[0], g[1], g[2], g[3] = min(g[0], b[0]), min(g[1], b[1]), max(g[2], b[2]), max(g[3], b[3])
                break
        else:
            groups.append(list(b))
    return groups


def line_groups(boxes: list[list[float]]) -> list[list[float]]:
    """Union of boxes lying on the same text line (vertical overlap)."""
    groups: list[list[float]] = []
    for b in sorted(boxes, key=lambda b: (b[1], b[0])):
        for g in groups:
            if min(g[3], b[3]) - max(g[1], b[1]) > 0.5 * min(g[3] - g[1], b[3] - b[1]):
                g[0], g[1], g[2], g[3] = min(g[0], b[0]), min(g[1], b[1]), max(g[2], b[2]), max(g[3], b[3])
                break
        else:
            groups.append(list(b))
    return groups
