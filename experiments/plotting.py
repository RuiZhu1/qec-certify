"""Shared figure style for the scripts in ``experiments/``.

Colors are the first categorical slots of the reference data-viz palette (blue, orange),
which pass the adjacent-pair colour-vision checks; references are drawn in neutral ink.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

SERIES = ("#2a78d6", "#eb6834")
PALETTE = ("#2a78d6", "#eb6834", "#1b9e77", "#7570b3", "#c44e52", "#8c6d31")
RAMP = ("#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281")
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
SURFACE = "#fcfcfb"


def ramp(n: int) -> list[str]:
    """Return ``n`` colours spread across the light-to-dark blue ramp."""
    if n <= 1:
        return [RAMP[-1]]
    return [RAMP[round(i * (len(RAMP) - 1) / (n - 1))] for i in range(n)]


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 9,
            "axes.edgecolor": BASELINE,
            "axes.labelcolor": INK_SECONDARY,
            "axes.titlesize": 9,
            "axes.titlecolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            "xtick.labelcolor": INK_SECONDARY,
            "ytick.labelcolor": INK_SECONDARY,
            "legend.frameon": False,
            "legend.labelcolor": INK,
            "lines.linewidth": 1.5,
            "lines.markersize": 5,
        }
    )


NICE_RATIOS = (1, 1.1, 1.2, 1.5, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000)


def ratio_ticks(ax) -> None:
    """Plain-number ticks on a log ratio axis (1, 1.2, 1.5, 2, ...), spaced at least a sixth
    of the axis apart so that they never collide."""
    low, high = ax.get_ylim()
    min_gap = (math.log(high) - math.log(low)) / 6
    ticks: list[float] = []
    for t in NICE_RATIOS:
        if low <= t <= high and (not ticks or math.log(t / ticks[-1]) >= min_gap):
            ticks.append(t)
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([f"{t:g}" for t in ticks])


def wilson_interval(num_errors: int, shots: int, z: float = 1.959964) -> tuple[float, float]:
    """Return the two-sided Wilson score interval ``(low, high)`` for ``num_errors / shots``."""
    if shots <= 0:
        raise ValueError("shots must be positive")
    p_hat = num_errors / shots
    z2 = z * z
    denom = 1.0 + z2 / shots
    center = (p_hat + z2 / (2.0 * shots)) / denom
    half = z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * shots)) / shots) / denom
    return max(0.0, center - half), min(1.0, center + half)


def panel_label(ax, label: str, x: float = -0.14, y: float = 1.06) -> None:
    """Draw a bold subpanel tag such as ``(a)`` in axes coordinates."""
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        color=INK,
        va="bottom",
        ha="left",
    )


def save_figure(fig, out: Path, dpi: int = 300) -> None:
    """Save ``fig`` to ``out``, creating parent directories and closing the figure."""
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
