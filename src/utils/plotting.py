"""Shared visual style for every figure of the report.

All figures use the same typeface, sizes and colours so that the document reads as a
single coherent piece rather than a collection of unrelated plots.
"""
from __future__ import annotations

import matplotlib

#: Class names as displayed in the figures.
CLASS_LABELS: dict[int, str] = {0: "no_oil_palm", 1: "oil_palm"}

#: Report palette: muted blue for the negative class, amber for the positive class.
BLUE = "#4a7a96"
AMBER = "#d98841"
GREY = "#6b6b6b"
GREEN = "#2e7d5b"
RED = "#a6342b"

#: Colour per experiment, used in the training curves.
EXPERIMENT_COLORS = {"baseline": BLUE, "tuned": AMBER}


def apply_report_style() -> None:
    """Set the matplotlib ``rcParams`` shared by all report figures.

    Serif type to match the LaTeX body text, font sizes that stay legible when the figure
    is scaled to page width, and no top or right spines.
    """
    matplotlib.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.titleweight": "normal",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "lines.linewidth": 1.6,
            "image.interpolation": "nearest",
        }
    )


def hide_axes(ax) -> None:
    """Show only the image: no spines, ticks or grid."""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
