"""Figure: gross qLDPC robustness scaling and accuracy-latency tradeoffs of hardness routing.

Reads ``sweep.json`` (e.g. ``runs/qldpc_robustness_fresh/sweep.json``) and
``hardness_prediction.json`` (e.g. ``runs/qldpc_hardness_predict/hardness_prediction.json``)
and plots:
(a) pooled LER with 95% Wilson CIs vs physical noise ``p`` across seeds;
(b) held-out LER vs mean single-shot latency (Pareto frontier highlighted);
(c) held-out LER vs p99 tail latency (Pareto frontier highlighted).

Usage::

    python experiments/plot_qldpc_tradeoffs.py \\
        --sweep runs/qldpc_robustness_fresh/sweep.json \\
        --hardness runs/qldpc_hardness_predict/hardness_prediction.json \\
        --out runs/figures/fig7_qldpc_tradeoffs.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
from plotting import (
    INK,
    INK_MUTED,
    INK_SECONDARY,
    PALETTE,
    SERIES,
    apply_style,
    panel_label,
    save_figure,
    wilson_interval,
)

DECODER_META = {
    "relay_bp": ("Relay-BP", SERIES[0], "o"),
    "relay_bp_fallback": ("Relay+LSD fallback", PALETTE[2], "D"),
    "relay_bp_predictive": ("Pred (bal.)", SERIES[1], "^"),
    "relay_bp_predictive_conservative": ("Pred (FPR<=2%)", PALETTE[3], "v"),
    "relay_bp_predictive_hybrid": ("Pred+Fallback", PALETTE[5], "P"),
    "bp_lsd": ("BP+LSD-0", PALETTE[4], "s"),
}

# Callout placements normalized to (x_frac * max_x, y_ler, ha) so spacing adapts cleanly.
MEAN_CALLOUTS = {
    "relay_bp": (0.05, 0.22, "left"),
    "relay_bp_predictive_conservative": (0.34, 0.29, "center"),
    "relay_bp_fallback": (0.44, 0.025, "center"),
    "relay_bp_predictive_hybrid": (0.68, 0.14, "left"),
    "relay_bp_predictive": (0.70, 0.36, "left"),
    "bp_lsd": (0.94, 0.53, "right"),
}

P99_CALLOUTS = {
    "relay_bp": (0.05, 0.21, "left"),
    "relay_bp_predictive_conservative": (0.32, 0.30, "center"),
    "relay_bp_fallback": (0.50, 0.025, "center"),
    "relay_bp_predictive_hybrid": (0.92, 0.22, "center"),
    "relay_bp_predictive": (0.68, 0.36, "left"),
    "bp_lsd": (0.94, 0.53, "right"),
}


def _pareto_frontier(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return points nondominated under simultaneous minimization of (x, y)."""
    ordered = sorted(points, key=lambda pt: (pt[0], pt[1]))
    frontier: list[tuple[float, float]] = []
    best_y = float("inf")
    for x, y in ordered:
        if y < best_y - 1e-12:
            frontier.append((x, y))
            best_y = y
    return frontier


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--hardness", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    sweep_data = json.loads(args.sweep.read_text())
    hardness_data = json.loads(args.hardness.read_text())

    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.5))

    # Panel (a): pooled fresh robustness across p and experiment seeds
    ax_a = axes[0]
    cells = sweep_data.get("cells", [])
    by_p: dict[float, list[dict]] = {}
    for cell in cells:
        p = float(cell["report"]["reference"]["p"])
        by_p.setdefault(p, []).append(cell)
    ps = sorted(by_p)

    for idx, (dec_key, dec_label, x_shift) in enumerate(
        (("relay_bp", "Relay-BP", -0.00006), ("bp_lsd", "BP+LSD-0", 0.00006))
    ):
        color = SERIES[idx]
        xs: list[float] = []
        ys: list[float] = []
        err_lo: list[float] = []
        err_hi: list[float] = []
        seed_xs: list[float] = []
        seed_ys: list[float] = []
        for p in ps:
            total_err = 0
            total_shots = 0
            for cell in by_p[p]:
                row = cell["report"]["decoders"].get(dec_key)
                if row is None:
                    continue
                total_err += int(row["num_errors"])
                total_shots += int(row["shots"])
                seed_xs.append(p + x_shift)
                seed_ys.append(float(row["ler"]))
            if total_shots > 0:
                pooled = total_err / total_shots
                lo, hi = wilson_interval(total_err, total_shots)
                xs.append(p + x_shift)
                ys.append(pooled)
                err_lo.append(max(0.0, pooled - lo))
                err_hi.append(max(0.0, hi - pooled))
        if seed_xs:
            ax_a.scatter(
                seed_xs,
                seed_ys,
                color=color,
                alpha=0.35,
                s=22,
                marker="x",
                zorder=2,
                label=f"{dec_label} (per seed)" if False else None,
            )
        if xs:
            ax_a.errorbar(
                xs,
                ys,
                yerr=[err_lo, err_hi],
                color=color,
                marker="o",
                markersize=5,
                capsize=3,
                elinewidth=1.1,
                label=dec_label,
                zorder=5 if dec_key == "relay_bp" else 3,
            )

    ax_a.set_yscale("symlog", linthresh=0.02, linscale=0.6)
    yticks = [0.0, 0.02, 0.05, 0.1, 0.2, 0.5]
    ax_a.yaxis.set_major_locator(FixedLocator(yticks))
    ax_a.yaxis.set_minor_locator(NullLocator())
    ax_a.set_yticklabels(["0", "0.02", "0.05", "0.1", "0.2", "0.5"])
    ax_a.set_ylim(-0.002, 0.72)
    if ps:
        ax_a.set_xticks(ps)
        ax_a.set_xticklabels([f"{p:g}" for p in ps])
        ax_a.set_xlim(min(ps) - 0.0005, max(ps) + 0.0007)
    ax_a.set_xlabel("physical error rate p")
    ax_a.set_ylabel("logical error rate (symlog)")
    ax_a.set_title("Gross [[144,12,12]] scaling")
    panel_label(ax_a, "(a)")
    ax_a.legend(loc="upper left", fontsize=8)

    # Panel (b) & (c): held-out accuracy vs mean and p99 latency
    decs = hardness_data.get("decoders", {})
    for ax, metric_key, callouts, xlabel, tag, title in (
        (
            axes[1],
            "mean_latency_ms",
            MEAN_CALLOUTS,
            "mean latency (s / shot)",
            "(b)",
            "Held-out accuracy vs mean latency",
        ),
        (
            axes[2],
            "p99_latency_ms",
            P99_CALLOUTS,
            "p99 tail latency (s / shot)",
            "(c)",
            "Held-out accuracy vs p99 tail",
        ),
    ):
        pts_for_frontier: list[tuple[float, float]] = []
        valid_entries = [
            (name, row)
            for name, row in decs.items()
            if row.get("performance") and metric_key in row["performance"]
        ]
        max_x = max(
            (float(row["performance"][metric_key]) / 1000.0 for _, row in valid_entries),
            default=1.0,
        )
        max_y = max(
            (float(row.get("ci_high", row["ler"])) for _, row in valid_entries),
            default=0.6,
        )

        for name, row in valid_entries:
            perf = row["performance"]
            x_sec = float(perf[metric_key]) / 1000.0
            ler = float(row["ler"])
            ci_lo = float(row.get("ci_low", ler))
            ci_hi = float(row.get("ci_high", ler))
            pts_for_frontier.append((x_sec, ler))

            label, color, marker = DECODER_META.get(name, (name, INK_SECONDARY, "o"))
            ax.errorbar(
                [x_sec],
                [ler],
                yerr=[[max(0.0, ler - ci_lo)], [max(0.0, ci_hi - ler)]],
                color=color,
                marker=marker,
                markersize=5.8,
                capsize=2.5,
                elinewidth=1.0,
                zorder=4,
            )
            if name in callouts:
                x_frac, ty, ha = callouts[name]
                ax.annotate(
                    label,
                    xy=(x_sec, ler),
                    xytext=(x_frac * max_x, ty),
                    textcoords="data",
                    ha=ha,
                    va="center",
                    fontsize=7.3,
                    color=INK,
                    arrowprops={
                        "arrowstyle": "-",
                        "color": INK_MUTED,
                        "lw": 0.7,
                        "shrinkA": 2,
                        "shrinkB": 4,
                    },
                    zorder=5,
                )
            else:
                ax.annotate(
                    label,
                    xy=(x_sec, ler),
                    xytext=(5, 4),
                    textcoords="offset points",
                    ha="left",
                    fontsize=7.3,
                    color=INK,
                    zorder=5,
                )

        frontier = _pareto_frontier(pts_for_frontier)
        if len(frontier) >= 2:
            ax.plot(
                [pt[0] for pt in frontier],
                [pt[1] for pt in frontier],
                color=SERIES[0],
                linestyle="--",
                linewidth=1.2,
                label="Pareto frontier",
                zorder=2,
            )
            ax.legend(loc="upper left", fontsize=7.6)

        ax.set_xlim(0.0, max_x * 1.24 if max_x > 0 else 1.0)
        ax.set_ylim(0.0, min(1.0, max_y * 1.12) if max_y > 0 else 0.7)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("held-out LER (p = 0.005)")
        ax.set_title(title)
        panel_label(ax, tag)

    fig.tight_layout()
    save_figure(fig, args.out, dpi=args.dpi)


if __name__ == "__main__":
    main()
