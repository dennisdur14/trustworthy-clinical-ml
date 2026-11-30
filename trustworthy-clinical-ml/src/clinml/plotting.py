"""Shared matplotlib style for the notebooks (light theme, colour-blind-checked palette).

Colour follows meaning everywhere in the project:
* COLORS["s1"], ["s2"], ["s3"]: categorical slots 1-3 (e.g. logistic regression,
  XGBoost, a third series). The first three slots pass all-pairs colour-vision checks.
* COLORS["increase"] / ["decrease"]: raises / lowers predicted risk (SHAP).
* COLORS["muted"]: reference lines (chance, ideal calibration, targets).
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

COLORS = {
    "s1": "#257de0",
    "s2": "#f47230",
    "s3": "#00b894",
    "increase": "#ec4647",
    "decrease": "#257de0",
    "neutral": "#c9c6d3",
    "muted": "#666666",
    "grid": "#e7e7e7",
    "axis": "#c2c2c2",
    "text": "#191919",
    "good": "#0aac23",
    "warning": "#fbb315",
    "critical": "#dc3c3d",
}
MODEL_COLORS = {"Logistic regression": COLORS["s1"], "XGBoost": COLORS["s2"], "Random forest": COLORS["s3"]}
SEQUENTIAL = ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def set_style() -> None:
    """Quiet axes, hairline grid, thin marks, and the project palette."""
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": COLORS["axis"],
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.labelcolor": COLORS["muted"],
            "xtick.color": COLORS["muted"],
            "ytick.color": COLORS["muted"],
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
            "lines.markersize": 6,
            "axes.prop_cycle": mpl.cycler(color=[COLORS["s1"], COLORS["s2"], COLORS["s3"]]),
            "font.family": "sans-serif",
        }
    )


def reference_line(ax, kind: str = "diagonal", value: float | None = None, **kw) -> None:
    """Thin grey reference: the diagonal (ideal calibration / chance ROC) or a constant."""
    style = {"color": COLORS["muted"], "linewidth": 1, "zorder": 0, **kw}
    if kind == "diagonal":
        lo, hi = ax.get_xlim()
        ax.plot([lo, hi], [lo, hi], **style)
    elif kind == "h":
        ax.axhline(value, **style)
    else:
        ax.axvline(value, **style)


def barh(ax, labels, values, color: str | None = None, fmt: str = "{:.3f}", label_values: bool = True) -> None:
    """Thin horizontal bars, largest at the top, values at the tips."""
    color = color or COLORS["s1"]
    y = range(len(labels))[::-1]
    ax.barh(list(y), list(values), height=0.55, color=color)
    ax.set_yticks(list(y), labels)
    ax.grid(axis="y", visible=False)
    if label_values:
        for yi, v in zip(y, values):
            ax.text(v, yi, " " + fmt.format(v), va="center", fontsize=8, color=COLORS["text"])


plt.rcParams["figure.constrained_layout.use"] = True
