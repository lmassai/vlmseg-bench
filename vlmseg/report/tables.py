"""LaTeX tables in the exact layout of the paper (to be pasted or \\input in sample-1col.tex)."""
from __future__ import annotations

import math

HARMONIZED_SHORT = {"title": "Tit.", "author": "Auth.", "affiliation": "Aff.", "abstract": "Abs.",
                    "section_heading": "Sec.", "body_text": "Body", "list": "List", "figure": "Fig.",
                    "table": "Tab.", "caption": "Cap.", "equation": "Eq.", "reference": "Ref."}


def _fmt(v, digits=3, pct=False):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "--"
    if pct:
        return f"{100 * v:.1f}"
    return f"{v:.{digits}f}"


def _bold_best(values: list[float | None], higher: bool = True) -> list[bool]:
    vals = [v for v in values if v is not None and not math.isnan(v)]
    if not vals:
        return [False] * len(values)
    best = max(vals) if higher else min(vals)
    return [v is not None and not math.isnan(v) and abs(v - best) < 1e-12 for v in values]


def _cells(values, digits=3, pct=False, higher=True, bold=True):
    flags = _bold_best(values, higher) if bold else [False] * len(values)
    return [(r"\textbf{%s}" % _fmt(v, digits, pct)) if f else _fmt(v, digits, pct) for v, f in zip(values, flags)]


def _rows_by_family(cfg, systems):
    fam = cfg["report"]["family"]
    order = [s for s in cfg["report"]["systems_order"] if s in systems]
    return [s for s in order if fam[s] == "tool"], [s for s in order if fam[s] == "vlm"]


def table_main(cfg, rep: dict, boot: dict | None = None, with_ci: bool = False) -> str:
    names = cfg["report"]["display_names"]
    tools, vlms = _rows_by_family(cfg, rep)
    systems = tools + vlms
    cols = ["P", "R", "F1", "mAP50", "mAP50_95", "time_s"]
    cells = {c: _cells([rep[s][c] for s in systems], 2 if c == "time_s" else 3,
                       higher=(c != "time_s")) for c in cols}
    if with_ci and boot:
        for c in ("F1", "mAP50", "mAP50_95"):
            for i, s in enumerate(systems):
                b = boot["systems"].get(s, {}).get(c)
                if b:
                    cells[c][i] += r"\,{\scriptsize[%s, %s]}" % (_fmt(b["lo"]), _fmt(b["hi"]))
    lines = []
    for fam, group in (("Tool", tools), ("VLM", vlms)):
        if not group:
            continue
        lines.append(r"\midrule")
        for k, s in enumerate(group):
            i = systems.index(s)
            lead = (r"\multirow{%d}{*}{%s}" % (len(group), fam)) if k == 0 else ""
            lines.append(f" {lead} & {names[s]} & " + " & ".join(cells[c][i] for c in cols) + r" \\")
    body = "\n".join(lines)
    return (r"""\begin{tabular}{@{}llcccccc@{}}
\toprule
Family & System & P & R & $F_1$ & mAP@0.5 & mAP@[.5:.95] & s/page \\
""" + body + "\n" + r"""\bottomrule
\end{tabular}""")


def table_perclass(cfg, rep: dict) -> str:
    names = cfg["report"]["display_names"]
    tools, vlms = _rows_by_family(cfg, rep)
    first = rep[(tools + vlms)[0]]
    classes = first["classes"]
    header = " & ".join(HARMONIZED_SHORT.get(c, c) for c in classes)
    per_col = {}
    systems = tools + vlms
    for j, c in enumerate(classes):
        vals = [rep[s]["per_class_AP50"][j] if rep[s]["covered"][j] else None for s in systems]
        per_col[c] = _cells([v if v is not None else float("nan") for v in vals])
    lines = []
    for group in (tools, vlms):
        if not group:
            continue
        lines.append(r"\midrule")
        for s in group:
            i = systems.index(s)
            lines.append(f"{names[s]} & " + " & ".join(per_col[c][i] for c in classes) + r" \\")
    return (r"\begin{tabular}{@{}l" + "c" * len(classes) + "@{}}\n\\toprule\nSystem & " + header + r" \\" + "\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}")


def table_dad(cfg, rep_dad: dict) -> str:
    names = cfg["report"]["display_names"]
    _, vlms = _rows_by_family(cfg, rep_dad)
    cols = ["P", "R", "F1", "mAP50"]
    cells = {c: _cells([rep_dad[s][c] for s in vlms]) for c in cols}
    lines = []
    for i, s in enumerate(vlms):
        cov = rep_dad[s]["coverage"]
        lines.append(f"{names[s]} & " + " & ".join(cells[c][i] for c in cols)
                     + f" & {cov['not_predicted']} & {cov['ap_zero']}" + r" \\")
    return (r"""\begin{tabular}{@{}lcccccc@{}}
\toprule
System & P & R & $F_1$ & mAP@0.5 & Not predicted & AP@0.5\,=\,0 \\
\midrule
""" + "\n".join(lines) + "\n" + r"""\bottomrule
\end{tabular}""")


def table_recloc(cfg, rep: dict) -> str:
    names = cfg["report"]["display_names"]
    tools, vlms = _rows_by_family(cfg, rep)
    systems = tools + vlms
    vals = {
        "pP": [rep[s]["presence"]["P"] for s in systems],
        "pR": [rep[s]["presence"]["R"] for s in systems],
        "miou": [rep[s]["localization"]["mean_iou"] for s in systems],
        "below": [rep[s]["localization"]["below"] for s in systems],
        "rec": [rep[s]["localization"]["recall"] for s in systems],
    }
    cells = {"pP": _cells(vals["pP"]), "pR": _cells(vals["pR"]), "miou": _cells(vals["miou"]),
             "below": _cells(vals["below"], pct=True, higher=False), "rec": _cells(vals["rec"])}
    lines = []
    for group in (tools, vlms):
        if not group:
            continue
        lines.append(r"\midrule")
        for s in group:
            i = systems.index(s)
            lines.append(f"{names[s]} & " + " & ".join(cells[k][i] for k in ("pP", "pR", "miou", "below", "rec")) + r" \\")
    return (r"""\begin{tabular}{@{}lccccc@{}}
\toprule
System & Presence P & Presence R & Mean IoU & Below 0.5 & Recall@0.5 \\
""" + "\n".join(lines) + "\n" + r"""\bottomrule
\end{tabular}""")


def table_errors(cfg, rep: dict) -> str:
    names = cfg["report"]["display_names"]
    fam = cfg["report"]["family"]
    tools, vlms = _rows_by_family(cfg, rep)
    keys = ["missing", "hallucination", "size", "split", "merge", "misclassification", "duplicate"]
    lines = []
    for group in (tools, vlms):
        if not group:
            continue
        lines.append(r"\midrule")
        for s in group:
            e = rep[s]["errors"]
            inv = "--" if fam[s] == "tool" else _fmt(rep[s]["status"]["invalid"], pct=True)
            lines.append(f"{names[s]} & " + " & ".join(_fmt(e[k], pct=True) for k in keys) + f" & {inv}" + r" \\")
    return (r"""\begin{tabular}{@{}lcccccccc@{}}
\toprule
System & Miss. & Hall. & Size & Split & Merge & Miscl. & Dup. & Invalid \\
""" + "\n".join(lines) + "\n" + r"""\bottomrule
\end{tabular}""")


def gt_counts_column(gt_stats_harmonized: dict, classes: list[str]) -> str:
    """Values for the #GT column of Table 2."""
    return "\n".join(f"% {c}: {gt_stats_harmonized.get(c, 0):,}" for c in classes)


def macros(rep: dict, boot: dict | None, prefix: str = "res") -> str:
    """\\newcommand macros with the values quoted in the text (e.g. \\resFOneMinerU)."""
    def key(s):
        return "".join(ch for ch in s.title() if ch.isalpha())
    out = ["% generated by vlmseg report; values for the text of the Results section"]
    names = {"F1": "FOne", "mAP50": "mAPFifty", "mAP50_95": "mAPFiftyNinetyFive", "area_F1": "AreaFOne",
             "time_s": "Time", "P": "P", "R": "R"}
    for s, r in rep.items():
        for m, n in names.items():
            v = r.get(m)
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                out.append(r"\newcommand{\%s%s%s}{%s}" % (prefix, n, key(s), _fmt(v, 2 if m == "time_s" else 3)))
    if boot:
        for c in boot.get("comparisons", []):
            tag = f"{key(c['a'])}vs{key(c['b'])}{names.get(c['metric'], key(c['metric']))}"
            out.append(r"\newcommand{\%sDiff%s}{%s}" % (prefix, tag, _fmt(c["diff"])))
            out.append(r"\newcommand{\%sDiffCI%s}{[%s, %s]}" % (prefix, tag, _fmt(c["lo"]), _fmt(c["hi"])))
            p = c["p"]
            out.append(r"\newcommand{\%sP%s}{%s}" % (prefix, tag, "<0.001" if p < 0.001 else f"{p:.3f}"))
    return "\n".join(out) + "\n"
