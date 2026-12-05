"""Figures of the paper (PDF, vector), drawn with matplotlib.

Colors: the eight categorical slots of the reference palette, assigned to the systems in the
fixed order of report.systems_order (slots 1-4 for the tools, 5-8 for the VLMs), so that each
system keeps its color in every figure. Identity is never carried by color alone: every series
also has its own marker and appears in the legend.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "o", "s", "^", "D"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
OK_COLOR, ERR_COLOR, GT_COLOR = PALETTE[0], PALETTE[1], "#52514e"

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def system_style(cfg: dict) -> dict:
    order = cfg["report"]["systems_order"]
    return {s: {"color": PALETTE[i % 8], "marker": MARKERS[i % 8]} for i, s in enumerate(order)}


def _axes_style(ax):
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def f1_vs_iou(cfg: dict, rep: dict, path: str | Path) -> Path:
    """F1 as a function of the IoU threshold; one panel per family, shared y axis."""
    taus = cfg["eval"]["f1_curve_thresholds"]
    style = system_style(cfg)
    names = cfg["report"]["display_names"]
    fam = cfg["report"]["family"]
    order = [s for s in cfg["report"]["systems_order"] if s in rep]
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.6), sharey=True)
    for ax, family, title in zip(axes, ("tool", "vlm"), ("Layout segmentation engines", "VLMs")):
        for s in (s for s in order if fam[s] == family):
            st = style[s]
            ax.plot(taus, rep[s]["f1_curve"], color=st["color"], marker=st["marker"], markersize=3.5,
                    linewidth=1.5, label=names[s])
        _axes_style(ax)
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlabel(r"IoU threshold $\tau$")
        ax.set_xlim(min(taus) - 0.02, max(taus) + 0.02)
        ax.set_ylim(0, 1)
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.28), ncol=2,
                  handlelength=1.6, columnspacing=1.0)
    axes[0].set_ylabel(r"$F_1$")
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def iou_histograms(cfg: dict, stats: dict, path: str | Path, detect_iou: float = 0.1) -> Path:
    """Distribution of the IoU of the detected regions (best compatible prediction), per system."""
    style = system_style(cfg)
    names = cfg["report"]["display_names"]
    order = [s for s in cfg["report"]["systems_order"] if s in stats]
    n = len(order)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.6, 1.5 * rows), sharex=True, sharey=True, squeeze=False)
    bins = np.linspace(detect_iou, 1.0, 19)
    for k, s in enumerate(order):
        ax = axes[k // cols][k % cols]
        v = stats[s].loc_iou
        v = v[v >= detect_iou]
        w = np.full(len(v), 1.0 / max(1, len(v)))
        ax.hist(v, bins=bins, weights=w, color=style[s]["color"], edgecolor="white", linewidth=0.6)
        ax.axvline(0.5, color=INK2, linewidth=0.6, linestyle=(0, (2, 2)))
        ax.set_title(names[s], loc="left")
        _axes_style(ax)
    for k in range(n, rows * cols):
        axes[k // cols][k % cols].axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("IoU")
    for row in axes:
        row[0].set_ylabel("Share")
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def qualitative(cfg: dict, gt_page, panels: list[tuple[str, object, list[bool]]], path: str | Path,
                image=None) -> Path:
    """Ground truth and predictions on one page.

    panels: (title, page, correct flags) for each prediction panel; correct boxes are drawn in
    blue and wrong ones in orange (dashed), so that the two outcomes differ also in line style.
    """
    n = 1 + len(panels)
    fig, axes = plt.subplots(1, n, figsize=(1.65 * n, 2.4))
    W, H = gt_page.width, gt_page.height

    def base(ax, title):
        if image is not None:
            ax.imshow(image, extent=(0, W, H, 0), cmap="gray" if getattr(image, "mode", "") == "L" else None,
                      vmin=0, vmax=255)
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ax.set_title(title, fontsize=7)

    base(axes[0], "Ground truth")
    for r in gt_page.regions:
        x1, y1, x2, y2 = r.bbox
        axes[0].add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=GT_COLOR, linewidth=0.8))
    for ax, (title, page, ok) in zip(axes[1:], panels):
        base(ax, title)
        for r, good in zip(page.regions, ok):
            x1, y1, x2, y2 = r.bbox
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                       edgecolor=OK_COLOR if good else ERR_COLOR, linewidth=0.8,
                                       linestyle="-" if good else (0, (3, 1.5))))
    fig.tight_layout(pad=0.3)
    path = Path(path)
    fig.savefig(path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return path


def _save(fig, path) -> Path:
    path = Path(path)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _legend_below(fig, axes, ncol=4, y=-0.02):
    handles, labels = [], []
    for ax in np.atleast_1d(axes):
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, frameon=False, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol,
               handlelength=1.6, columnspacing=1.2)


def recognition_localization(cfg: dict, rep: dict, path: str | Path) -> Path:
    """Left: page-level presence recall vs share of ground-truth regions found (IoU >= 0.1).
    Right: share of regions found vs mean IoU of the found regions. One point per system."""
    style = system_style(cfg)
    names = cfg["report"]["display_names"]
    fam = cfg["report"]["family"]
    order = [s for s in cfg["report"]["systems_order"] if s in rep]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.6, 2.5))
    for s in order:
        st = style[s]
        pres = rep[s]["presence"]["R"]
        loc = rep[s]["localization"]
        kw = dict(color=st["color"], marker=st["marker"], s=34, linewidths=0.8, zorder=3,
                  edgecolors="white", label=names[s])
        a1.scatter(pres, loc["found"], **kw)
        a2.scatter(loc["found"], loc["mean_iou"], **kw)
    a1.plot([0, 1], [0, 1], color=INK2, linewidth=0.6, linestyle=(0, (2, 2)), zorder=1)
    a1.set_xlim(0.6, 1.0)
    a1.set_ylim(0.4, 1.0)
    a1.set_xlabel("Presence recall (page level)")
    a1.set_ylabel(r"Regions found (IoU $\geq$ 0.1)")
    a1.set_title("Recognition vs. detection", loc="left")
    a2.set_xlim(0.4, 1.0)
    a2.set_ylim(0.4, 0.7)
    a2.set_xlabel(r"Regions found (IoU $\geq$ 0.1)")
    a2.set_ylabel("Mean IoU of found regions")
    a2.set_title("Detection vs. localization", loc="left")
    for ax in (a1, a2):
        _axes_style(ax)
    fig.tight_layout(w_pad=2.0)
    _legend_below(fig, a1, ncol=4)
    return _save(fig, path)


ERROR_ORDER = ["missing", "hallucination", "size", "split", "merge", "misclassification", "duplicate"]
ERROR_NAMES = {"missing": "Missing", "hallucination": "Hallucination", "size": "Size", "split": "Split",
               "merge": "Merge", "misclassification": "Misclassification", "duplicate": "Duplicate"}


def error_bars(cfg: dict, rep: dict, path: str | Path) -> Path:
    """Share of each structural error type, one horizontal stacked bar per system."""
    names = cfg["report"]["display_names"]
    fam = cfg["report"]["family"]
    order = [s for s in cfg["report"]["systems_order"] if s in rep]
    tools = [s for s in order if fam[s] == "tool"]
    vlms = [s for s in order if fam[s] == "vlm"]
    rows = tools + [None] + vlms if tools and vlms else tools + vlms
    fig, ax = plt.subplots(figsize=(5.6, 2.5))
    y = np.arange(len(rows))[::-1].astype(float)
    for k, e in enumerate(ERROR_ORDER):
        left = None
        for yi, s in zip(y, rows):
            if s is None:
                continue
            base = sum(100 * rep[s]["errors"][x] for x in ERROR_ORDER[:k])
            ax.barh(yi, 100 * rep[s]["errors"][e], left=base, height=0.72, color=PALETTE[k],
                    edgecolor="white", linewidth=0.8, label=ERROR_NAMES[e] if left is None else None)
            left = base
    ax.set_yticks([yi for yi, s in zip(y, rows) if s is not None])
    ax.set_yticklabels([names[s] for s in rows if s is not None])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of the errors of the system (%)")
    ax.grid(True, axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    _legend_below(fig, ax, ncol=7, y=0.0)
    return _save(fig, path)


def perclass_heatmap(cfg: dict, rep: dict, path: str | Path, short: dict | None = None) -> Path:
    """AP@0.5 per system and harmonized class; classes not provided by a system are left blank."""
    from matplotlib.colors import LinearSegmentedColormap
    names = cfg["report"]["display_names"]
    fam = cfg["report"]["family"]
    order = [s for s in cfg["report"]["systems_order"] if s in rep]
    classes = rep[order[0]]["classes"]
    short = short or {}
    M = np.array([[rep[s]["per_class_AP50"][j] if rep[s]["covered"][j] else np.nan
                   for j in range(len(classes))] for s in order], dtype=float)
    cmap = LinearSegmentedColormap.from_list("seq", ["#f3f7fc", "#9cc0ea", "#2a78d6", "#123f78"])
    cmap.set_bad("#ffffff")
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v):
                ax.text(j, i, "–", ha="center", va="center", fontsize=6.5, color=INK2)
            else:
                ax.text(j, i, f"{v:.2f}".lstrip("0") if v < 1 else "1.00", ha="center", va="center",
                        fontsize=6.5, color="white" if v >= 0.55 else INK)
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels([short.get(c, c) for c in classes], rotation=0)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([names[s] for s in order])
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    n_tools = sum(fam[s] == "tool" for s in order)
    if 0 < n_tools < len(order):
        ax.axhline(n_tools - 0.5, color="white", linewidth=3)
    ax.set_xticks(np.arange(-0.5, len(classes)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(order)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="minor", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("AP@0.5")
    cb.outline.set_visible(False)
    fig.tight_layout()
    return _save(fig, path)


def recall_by_size(cfg: dict, size: dict, path: str | Path, key: str = "localized") -> Path:
    """Share of ground-truth regions found with IoU >= 0.5 (key='localized') or >= 0.1 (key='found'),
    as a function of the area of the region; one panel per family."""
    style = system_style(cfg)
    names = cfg["report"]["display_names"]
    fam = cfg["report"]["family"]
    order = [s for s in cfg["report"]["systems_order"] if s in size["systems"]]
    labels = [lab.replace("-", "\u2013") for lab in size["bin_labels"]]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.6), sharey=True)
    for ax, family, title in zip(axes, ("tool", "vlm"), ("Layout segmentation engines", "VLMs")):
        for s in (s for s in order if fam[s] == family):
            v = np.array([np.nan if b is None else b for b in size["systems"][s][key]], dtype=float)
            st = style[s]
            ax.plot(x, v, color=st["color"], marker=st["marker"], markersize=3.5, linewidth=1.5, label=names[s])
        _axes_style(ax)
        ax.set_title(title, loc="left", color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlabel("Region area (% of the page)")
        ax.set_ylim(0, 1)
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.28), ncol=2,
                  handlelength=1.6, columnspacing=1.0)
    axes[0].set_ylabel(r"Regions with IoU $\geq$ 0.5" if key == "localized" else r"Regions with IoU $\geq$ 0.1")
    fig.tight_layout()
    return _save(fig, path)
