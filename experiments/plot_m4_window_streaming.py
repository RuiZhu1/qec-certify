"""Figure: accuracy convergence and streaming tail latency of overlapping-window MWPM.

Compares naive boundary-heuristic commits (``delayed_commit``) against two-region
overlapping windows (``overlapping_window``) on matched shots at ``R = d``, and shows
steady-state window-width convergence and per-round tail latency at ``R = 3d``.

Usage::

    python experiments/plot_m4_window_streaming.py \\
        --delayed runs/m4_window_sweep/paired_analysis.json \\
        --overlap runs/m4_overlapping_window_sweep/paired_analysis.json \\
        --long runs/m4_overlapping_window_long/paired_analysis.json \\
        --out runs/figures/fig4_m4_window_streaming.png
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator
from plotting import (
    BASELINE,
    INK,
    INK_SECONDARY,
    PALETTE,
    SURFACE,
    apply_style,
    panel_label,
    ramp,
    save_figure,
)


def _filter_rows(path: Path, decoder: str) -> list[dict]:
    data = json.loads(path.read_text())
    return [row for row in data.get("rows", []) if row.get("decoder") == decoder]


def _group_by_distance(rows: list[dict]) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = {}
    for row in rows:
        d = int(row["distance"])
        grouped.setdefault(d, []).append(row)
    for d in grouped:
        grouped[d].sort(key=lambda r: int(r["window_rounds"]))
    return dict(sorted(grouped.items()))


def _spaced_int_ticks(values: list[int], min_log_gap: float = 0.22) -> list[int]:
    ticks: list[int] = []

    for v in sorted(set(values)):
        if v <= 0:
            continue
        if not ticks or math.log(v / ticks[-1]) >= min_log_gap:
            ticks.append(v)
    if values and max(values) not in ticks:
        if ticks and math.log(max(values) / ticks[-1]) < min_log_gap * 0.7:
            ticks[-1] = max(values)
        else:
            ticks.append(max(values))
    return ticks


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--delayed", type=Path, required=True)
    parser.add_argument("--overlap", type=Path, required=True)
    parser.add_argument("--long", type=Path, required=True)
    parser.add_argument("--decoder", default="mwpm", choices=("mwpm", "mwpm_correlated"))
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    delayed_by_d = _group_by_distance(_filter_rows(args.delayed, args.decoder))
    overlap_by_d = _group_by_distance(_filter_rows(args.overlap, args.decoder))
    long_by_d = _group_by_distance(_filter_rows(args.long, args.decoder))

    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.3))

    # Panel (a): delayed_commit vs overlapping_window on matched R = d sweep
    ax = axes[0]
    sweep_distances = sorted(set(delayed_by_d) | set(overlap_by_d))
    all_w_a: list[int] = []
    method_handles = [
        Line2D(
            [],
            [],
            color=INK_SECONDARY,
            linestyle="--",
            marker="o",
            mfc=SURFACE,
            label="delayed commit",
        ),
        Line2D([], [], color=INK_SECONDARY, linestyle="-", marker="o", label="overlapping window"),
        Line2D([], [], color=BASELINE, linestyle=":", linewidth=1.2, label="full history (W = d)"),
    ]
    for idx, d in enumerate(sweep_distances):
        color = PALETTE[idx % len(PALETTE)]
        if d in delayed_by_d:
            rows = delayed_by_d[d]
            w = [int(r["window_rounds"]) for r in rows]
            y = [float(r["window_ler"]) for r in rows]
            all_w_a.extend(w)
            ax.plot(
                w,
                y,
                color=color,
                linestyle="--",
                marker="o",
                markerfacecolor=SURFACE,
                markeredgecolor=color,
                linewidth=1.3,
                zorder=3,
            )
        if d in overlap_by_d:
            rows = overlap_by_d[d]
            w = [int(r["window_rounds"]) for r in rows]
            y = [float(r["window_ler"]) for r in rows]
            full_ler = float(rows[0]["full_history_ler"])
            all_w_a.extend(w)
            ax.axhline(full_ler, color=color, linestyle=":", linewidth=1.0, alpha=0.7, zorder=1)
            ax.plot(w, y, color=color, linestyle="-", marker="o", zorder=4, label=f"d = {d}")
    if all_w_a:
        w_ticks = sorted(set(all_w_a))
        ax.set_xticks(w_ticks)
    ax.set_xlabel("window width W (rounds)")
    ax.set_ylabel("logical error rate (R = d)")
    ax.set_title("Paired boundary fix (R = d)")
    panel_label(ax, "(a)")
    dist_handles, dist_labels = ax.get_legend_handles_labels()
    ax.legend(
        dist_handles + method_handles,
        dist_labels + [h.get_label() for h in method_handles],
        loc="upper right",
        fontsize=7.5,
    )

    # Panel (b) & (c): steady-state R = 3d convergence and latency
    long_distances = sorted(long_by_d)
    colors_long = ramp(len(long_distances))
    ax_b = axes[1]
    ax_c = axes[2]
    ax_b.axhline(1.0, color=BASELINE, linewidth=1.1, zorder=1, label="full history (1.0)")

    all_w_long: list[int] = []
    for d, color in zip(long_distances, colors_long, strict=True):
        rows = long_by_d[d]
        w = [int(r["window_rounds"]) for r in rows]
        all_w_long.extend(w)
        ratios = [float(r["window_ler"]) / float(r["full_history_ler"]) for r in rows]
        pvals = [float(r["mcnemar_pvalue"]) for r in rows]
        lat_us = [float(r["p99_round_latency_ms"]) * 1000.0 for r in rows]
        r_total = rows[0].get("rounds")
        d_label = f"d = {d}" if r_total is None else f"d = {d} (R={r_total})"

        # Panel (b): LER ratio
        ax_b.plot(w, ratios, color=color, marker="o", label=d_label, zorder=3)
        nonsig = [(wi, ri) for wi, ri, pv in zip(w, ratios, pvals, strict=True) if pv >= 0.05]
        if nonsig:
            ax_b.scatter(
                [p[0] for p in nonsig],
                [p[1] for p in nonsig],
                s=68,
                facecolors="none",
                edgecolors=INK,
                linewidths=1.0,
                zorder=4,
            )

        # Panel (c): p99 per-round latency (microseconds)
        if len(w) > 1:
            ax_c.plot(w[:-1], lat_us[:-1], color=color, marker="o", label=d_label, zorder=3)
            ax_c.plot(
                w[-2:],
                lat_us[-2:],
                color=color,
                linestyle=":",
                linewidth=1.1,
                zorder=2,
            )
        else:
            ax_c.plot(w, lat_us, color=color, marker="o", label=d_label, zorder=3)
        ax_c.scatter(
            [w[-1]],
            [lat_us[-1]],
            color=color,
            marker="s",
            s=36,
            edgecolors=INK,
            linewidths=0.6,
            zorder=4,
        )

    long_ticks = _spaced_int_ticks(all_w_long)
    for axis in (ax_b, ax_c):
        axis.set_xscale("log")
        if long_ticks:
            axis.xaxis.set_major_locator(FixedLocator(long_ticks))
            axis.xaxis.set_minor_locator(NullLocator())
            axis.set_xticklabels([str(t) for t in long_ticks])
        axis.set_xlabel("window width W (rounds, log)")

    ax_b.set_ylabel("LER / full-history LER")
    ax_b.set_title("Steady-state accuracy (R = 3d)")
    panel_label(ax_b, "(b)")
    b_handles, b_labels = ax_b.get_legend_handles_labels()
    ring_handle = Line2D(
        [],
        [],
        linestyle="None",
        marker="o",
        markersize=7.5,
        markerfacecolor="none",
        markeredgecolor=INK,
        label="McNemar p ≥ 0.05",
    )
    ax_b.legend(
        [*b_handles, ring_handle],
        [*b_labels, "McNemar p ≥ 0.05"],
        loc="upper right",
        fontsize=7.5,
    )

    ax_c.set_ylabel("p99 round latency (µs)")
    ax_c.set_title("Streaming tail latency (R = 3d)")
    panel_label(ax_c, "(c)")
    c_handles, c_labels = ax_c.get_legend_handles_labels()
    full_marker = Line2D(
        [],
        [],
        linestyle="None",
        marker="s",
        markersize=5.5,
        markerfacecolor=INK_SECONDARY,
        markeredgecolor=INK,
        label="full history (W = R)",
    )
    ax_c.legend(
        [*c_handles, full_marker],
        [*c_labels, "full history (W = R)"],
        loc="upper left",
        fontsize=7.5,
    )

    fig.tight_layout()
    save_figure(fig, args.out, dpi=args.dpi)


if __name__ == "__main__":
    main()
