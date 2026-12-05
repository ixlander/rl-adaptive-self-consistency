"""One visual system for every figure: fixed entity -> color/marker mapping, thin marks.

Colors follow the *entity*, never its rank, and every series also has a distinct marker and
line style, so identity never relies on color alone (CVD / grayscale print).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

# Validated categorical palette (light mode), assigned in fixed order.
PALETTE = {
    "blue": "#257de0",
    "orange": "#f47230",
    "aqua": "#00b894",
    "yellow": "#f2a600",
    "magenta": "#ee7fac",
    "green": "#008a17",
    "violet": "#6a4ce2",
    "red": "#ec4647",
}
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
NEUTRAL = "#9c9c9c"

#: entity -> (label, color, marker, linestyle)
SERIES: dict[str, tuple[str, str, str, str]] = {
    "rl": ("Q-learning (votes+conf)", PALETTE["blue"], "o", "-"),
    "rl_votes": ("Q-learning (votes only)", PALETTE["aqua"], "s", "-"),
    "fixed_k": ("Fixed-k SC", PALETTE["orange"], "^", "--"),
    "ratio": ("Ratio threshold", PALETTE["violet"], "v", ":"),
    "asc": ("Adaptive-Consistency", PALETTE["yellow"], "D", "-."),
    "esc": ("ESC", PALETTE["magenta"], "P", "--"),
    "dp": ("DP-optimal (reference)", PALETTE["green"], "X", "none"),
    "oracle": ("Oracle (upper bound)", NEUTRAL, "*", "none"),
    "double_q": ("Double Q-learning (votes+conf)", PALETTE["red"], "h", "-"),
}


def apply() -> None:
    """Global matplotlib defaults (fonts >= 10pt, recessive grid and spines)."""
    mpl.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.edgecolor": NEUTRAL,
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "text.color": TEXT,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 2.0,
            "lines.markersize": 6,
            "legend.frameon": False,
            "figure.dpi": 100,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
        }
    )


def style(key: str) -> dict[str, Any]:
    label, color, marker, ls = SERIES[key]
    return {"label": label, "color": color, "marker": marker, "linestyle": ls}


def save(fig: Any, out_dir: Path, name: str) -> list[Path]:
    """Save as PNG (200 dpi) and PDF, without timestamps so the files are reproducible."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.png", out_dir / f"{name}.pdf"]
    fig.savefig(paths[0], dpi=200)
    fig.savefig(paths[1], metadata={"CreationDate": None})
    plt.close(fig)
    return paths
