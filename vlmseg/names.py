"""Matching of article names across tools.

The outputs of the tools do not always keep the exact file name of the PDF: some collapse
repeated spaces, drop or replace punctuation, or change the Unicode form of accented letters.
Names are therefore compared through a key that ignores these differences.
"""
import re
import unicodedata

_SEP = re.compile(r"[\W_]+")
_EXT = (".json", ".pdf", ".xml", ".csv", ".txt")


def name_key(name: str) -> str:
    """Comparison key of an article or file name: Unicode NFKC, case-folded, extensions removed,
    and every run of spaces, punctuation, or underscores replaced by one space."""
    s = unicodedata.normalize("NFKC", str(name)).casefold().strip()
    changed = True
    while changed:
        changed = False
        for ext in _EXT:
            if s.endswith(ext):
                s = s[: -len(ext)].rstrip()
                changed = True
    return _SEP.sub(" ", s).strip()


def find_key(text_key: str, key: str) -> bool:
    """True if `key` occurs in `text_key` as a sequence of whole tokens."""
    i = text_key.find(key)
    while i >= 0:
        j = i + len(key)
        if (i == 0 or text_key[i - 1] == " ") and (j == len(text_key) or text_key[j] == " "):
            return True
        i = text_key.find(key, i + 1)
    return False


def one_word_apart(a_key: str, b_key: str, min_tokens: int = 5) -> bool:
    """True if two name keys have the same tokens except one word (letters only, so that article
    identifiers such as BRB3-10-e01444 / BRB3-10-e01465 are never confused). Used only as a last
    resort for names that match nothing else, e.g. a title in which one word was replaced."""
    a, b = a_key.split(), b_key.split()
    if len(a) != len(b) or len(a) < min_tokens:
        return False
    diff = [(x, y) for x, y in zip(a, b) if x != y]
    return len(diff) == 1 and diff[0][0].isalpha() and diff[0][1].isalpha()


def approx_pairs(left: list[str], right: list[str]) -> dict[str, str]:
    """One-to-one pairs (left name -> right name) between names that are one word apart, when each
    has exactly one such candidate on the other side."""
    lk = {x: name_key(x) for x in left}
    rk = {y: name_key(y) for y in right}
    cand = {x: [y for y in right if one_word_apart(lk[x], rk[y])] for x in left}
    back = {}
    for x, ys in cand.items():
        for y in ys:
            back.setdefault(y, []).append(x)
    return {x: ys[0] for x, ys in cand.items() if len(ys) == 1 and len(back[ys[0]]) == 1}


_PDF_INDEX: dict[str, dict[str, "object"]] = {}


def resolve_pdf(pdf_dir, pdf_pattern: str, doc_id: str):
    """Path of the PDF of an article: the configured pattern, otherwise the file of the folder with
    the same name up to name_key, otherwise the only file one word apart. None if not found."""
    from pathlib import Path

    if not pdf_dir:
        return None
    p = Path(pdf_dir) / pdf_pattern.format(doc_id=doc_id)
    if p.exists():
        return p
    d = str(pdf_dir)
    if d not in _PDF_INDEX:
        idx = {}
        if Path(d).is_dir():
            for f in sorted(Path(d).iterdir()):
                if f.suffix.lower() == ".pdf":
                    idx.setdefault(name_key(f.name), f)
        _PDF_INDEX[d] = idx
    idx = _PDF_INDEX[d]
    k = name_key(pdf_pattern.format(doc_id=doc_id))
    if k in idx:
        return idx[k]
    hits = [f for fk, f in idx.items() if one_word_apart(k, fk)]
    return hits[0] if len(hits) == 1 else None
