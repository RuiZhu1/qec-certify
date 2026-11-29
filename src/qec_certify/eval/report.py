"""Generate consolidated markdown and JSON benchmark summaries from ``runs/`` outputs.

Usage::

    python -m qec_certify.eval.report --runs-dir runs --out runs/summary_report.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ARTIFACTS: tuple[tuple[str, str], ...] = (
    ("m1_scaling", "m1_scaling_depolarizing/baselines.json"),
    ("m2_mlp_d3", "m2_mlp_d3/mlp_report.json"),
    ("m2_mlp_d5", "m2_mlp_d5/mlp_report.json"),
    ("m3_biased", "m3_biased/baselines.json"),
    ("m3_correlated", "m3_correlated/baselines.json"),
    ("m4_overlapping_sweep", "m4_overlapping_window_sweep/paired_analysis.json"),
    ("m4_overlapping_long", "m4_overlapping_window_long/paired_analysis.json"),
    ("circuit_mismatch", "circuit_mismatch/mismatch.json"),
    ("qldpc_robustness", "qldpc_robustness_fresh/sweep.json"),
    ("qldpc_hardness_predict", "qldpc_hardness_predict/hardness_prediction.json"),
    ("bounds_benchmark", "bounds_benchmark/bounds.json"),
    ("hybrid_decoder", "hybrid_decoder/hybrid.json"),
)


def _extract_commit(data: dict[str, Any]) -> str | None:
    if data.get("git_commit"):
        return str(data["git_commit"])
    if data.get("cells"):
        first_report = data["cells"][0].get("report", {})
        if first_report.get("git_commit"):
            return str(first_report["git_commit"])
    return None


def _load_artifacts(runs_dir: Path) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    loaded: dict[str, dict[str, Any]] = {}
    audit: list[dict[str, Any]] = []
    for key, rel_path in ARTIFACTS:
        path = runs_dir / rel_path
        if not path.exists():
            audit.append({"artifact": key, "path": rel_path, "present": False, "git_commit": None})
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        loaded[key] = data
        commit = _extract_commit(data)
        audit.append(
            {
                "artifact": key,
                "path": rel_path,
                "present": True,
                "git_commit": commit,
                "dirty": bool(commit and commit.endswith("-dirty")),
            }
        )
    return loaded, audit


def generate_summary_report(runs_dir: Path) -> tuple[str, dict[str, Any]]:
    """Build a consolidated Markdown report and structured manifest from ``runs_dir``."""
    loaded, audit = _load_artifacts(runs_dir)
    lines: list[str] = [
        "# qec-certify Consolidated Benchmark Report",
        "",
        "Generated programmatically from JSON outputs in "
        f"`{runs_dir}`; no numbers are hand-entered.",
        "",
        "## 1. Provenance & Clean-Commit Audit",
        "",
        "| Artifact | Path | Status | Git Commit | Dirty |",
        "|---|---|---|---|---|",
    ]
    for item in audit:
        status = "present" if item["present"] else "missing"
        commit = item["git_commit"] or "n/a"
        dirty = str(item.get("dirty", False)) if item["present"] else "-"
        lines.append(
            f"| `{item['artifact']}` | `{item['path']}` | {status} | `{commit}` | {dirty} |"
        )

    sections_summary: dict[str, Any] = {}

    if "m1_scaling" in loaded:
        lines += [
            "",
            "## 2. M1 Distance Scaling (Code-Capacity Depolarizing)",
            "",
            "| d | p | MWPM LER | Corr-MWPM LER | Exact/Sweep ML LER | MWPM / ML |",
            "|---|---|---:|---:|---:|---:|",
        ]
        m1_rows = []
        for entry in loaded["m1_scaling"]["results"]:
            decs = entry["decoders"]
            mwpm = decs.get("mwpm", {}).get("ler")
            corr = decs.get("mwpm_correlated", {}).get("ler")
            ml = (decs.get("ml_exact") or decs.get("ml_sweep") or {}).get("ler")
            ratio = (mwpm / ml) if (mwpm is not None and ml) else None
            mwpm_s = "-" if mwpm is None else format(mwpm, ".4e")
            corr_s = "-" if corr is None else format(corr, ".4e")
            ml_s = "-" if ml is None else format(ml, ".4e")
            ratio_s = "-" if ratio is None else format(ratio, ".3f")
            lines.append(
                f"| {entry['distance']} | {entry['p']:g} | "
                f"{mwpm_s} | {corr_s} | {ml_s} | {ratio_s} |"
            )
            m1_rows.append({"distance": entry["distance"], "p": entry["p"], "mwpm": mwpm, "ml": ml})
        sections_summary["m1_scaling"] = m1_rows

    for m2_key, title in (("m2_mlp_d3", "M2 MLP vs Lookup (d=3)"), ("m2_mlp_d5", "M2 MLP (d=5)")):
        if m2_key not in loaded:
            continue
        lines += [
            "",
            f"## 3. {title}",
            "",
            "| p | Train Shots | MWPM Exact | Exact ML | Lookup G | MLP G (mean) | Gap Closed |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for entry in loaded[m2_key]["results"]:
            refs = entry["references"]
            mwpm_ex = refs["mwpm"]["exact_ler"]
            ml_ex = refs["ml_exact"]["exact_ler"]
            lookups = {row["train_shots"]: row for row in entry.get("lookup", [])}
            for mlp_row in entry.get("mlp", []):
                n_tr = mlp_row["train_shots"]
                l_g = lookups[n_tr]["gap_ratio"]["mean"] if n_tr in lookups else None
                m_g = mlp_row["gap_ratio"]["mean"]
                gc = mlp_row["gap_closed"]["mean"] if mlp_row.get("gap_closed") else None
                l_s = "-" if l_g is None else format(l_g, ".3f")
                gc_s = "-" if gc is None else format(gc, ".3f")
                lines.append(
                    f"| {entry['p']:g} | {n_tr} | {mwpm_ex:.4e} | {ml_ex:.4e} | "
                    f"{l_s} | {m_g:.3f} | {gc_s} |"
                )

    for m4_key, title in (
        ("m4_overlapping_sweep", "M4 Overlapping Window vs Full History (p=0.01, R=d)"),
        ("m4_overlapping_long", "M4 Overlapping Window Steady State (p=0.005, R=3d)"),
    ):
        if m4_key not in loaded:
            continue
        lines += [
            "",
            f"## 4. {title}",
            "",
            "| d | R | W | Decoder | Full LER | Window LER | McNemar p | p99 (ms) | Thr (r/s) |",
            "|---|---|---|---------|---:|---:|---:|---:|---:|",
        ]
        for row in loaded[m4_key]["rows"]:
            lines.append(
                f"| {row['distance']} | {row.get('rounds', row['distance'])} | "
                f"{row['window_rounds']} | `{row['decoder']}` | {row['full_history_ler']:.4f} | "
                f"{row['window_ler']:.4f} | {row['mcnemar_pvalue']:.2e} | "
                f"{row['p99_round_latency_ms']:.4f} | {row['throughput_rounds_per_second']:.0f} |"
            )

    if "circuit_mismatch" in loaded:
        lines += [
            "",
            "## 5. M4 Circuit-Level Noise Mismatch & Unlabeled Syndrome Calibration",
            "",
            "| d | Prior | Decoder | LER | Weight MAE |",
            "|---|---|---|---:|---:|",
        ]
        for entry in loaded["circuit_mismatch"]["results"]:
            d = entry["distance"]
            for row in entry["decoders"].values():
                mae = entry["priors"][row["prior"]]["dem_discrepancy"]["weight_mae"]
                mae_s = "-" if mae is None else format(mae, ".4f")
                lines.append(
                    f"| {d} | `{row['prior']}` | `{row['decoder']}` | {row['ler']:.4f} | {mae_s} |"
                )

    if "qldpc_robustness" in loaded:
        lines += [
            "",
            "## 6. qLDPC Gross [[144,12,12]] Fresh-State Robustness & Hardness Routing",
            "",
            "| p | Seed | BP+LSD Errors | Relay-BP Errors | McNemar p | Relay Mean (ms) |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for cell in loaded["qldpc_robustness"]["cells"]:
            rep = cell["report"]
            p = rep["reference"]["p"]
            decs = rep["decoders"]
            bp = decs["bp_lsd"]
            rl = decs["relay_bp"]
            paired = (
                rep.get("paired_comparison")
                or rep.get("pairwise_comparisons", {}).get("bp_lsd__vs__relay_bp")
                or {}
            )
            pval = paired.get("mcnemar_pvalue")
            pval_s = "-" if pval is None else format(pval, ".2e")
            mean_ms = rl.get("performance", {}).get("mean_latency_ms")
            mean_s = "-" if mean_ms is None else format(mean_ms, ".1f")
            lines.append(
                f"| {p:g} | {cell['experiment_seed']} | {bp['num_errors']}/{bp['shots']} | "
                f"{rl['num_errors']}/{rl['shots']} | {pval_s} | {mean_s} |"
            )

    if "qldpc_hardness_predict" in loaded:
        hp = loaded["qldpc_hardness_predict"]
        lines += [
            "",
            "### Held-Out Pre-Decode Hardness Routing (Stop Decision)",
            "",
            f"- Test ROC-AUC: `{hp['model_metrics']['test']['roc_auc']:.3f}`",
            "",
            "| Decoder | LER | Fallback Calls | Mean (ms) | p99 (ms) |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, row in hp["decoders"].items():
            perf = row.get("performance", {})
            lines.append(
                f"| `{name}` | {row['ler']:.4f} | {row.get('fallback_calls', '-')} | "
                f"{perf.get('mean_latency_ms', 0):.1f} | {perf.get('p99_latency_ms', 0):.1f} |"
            )

    if "bounds_benchmark" in loaded:
        lines += [
            "",
            "## 7. M5 Tier-2 Analytic Lower Bounds & Certificates",
            "",
            "| Panel | Code | p | Analytic LB | Source | ML / Achieved | LB / ML |",
            "|---|---|---:|---:|---|---:|---:|",
        ]
        for panel, rows in loaded["bounds_benchmark"]["panels"].items():
            for cert in rows:
                code = cert["code"]
                label = f"{code.get('name', code['family'])}_d{code['distance']}"
                lb = cert["lower_bound"]
                ml_ref = cert.get("exact_ml_reference")
                ach = cert.get("achieved")
                ref_str = (
                    f"ML={ml_ref['ler']:.3e}"
                    if ml_ref
                    else (f"{ach['decoder']}={ach['ler']:.3e}" if ach else "-")
                )
                ratio = cert.get("optimality_gaps", {}).get("analytic_lower_over_exact_ml")
                ratio_s = "-" if ratio is None else format(ratio, ".3f")
                lines.append(
                    f"| `{panel}` | `{label}` | {cert['noise'].get('p', 0):g} | "
                    f"{lb['value']:.4e} | `{lb['tightest_source']}` | {ref_str} | {ratio_s} |"
                )

    if "hybrid_decoder" in loaded:
        lines += [
            "",
            "## 8. Phase 4 Hybrid ResidualMLP vs Noise-Aware Classical Baselines",
            "",
        ]
        for panel, entries in loaded["hybrid_decoder"]["panels"].items():
            lines += [
                f"### {panel}",
                "",
                "| d | Decoder | Kind | LER (mean) | Std |",
                "|---|---|---|---:|---:|",
            ]
            for entry in entries:
                d = entry["distance"]
                for name, row in entry["references"].items():
                    lines.append(f"| {d} | `{name}` | reference | {row['ler']:.4f} | - |")
                for name, agg in entry["learned"].items():
                    ler = agg["ler"]
                    lines.append(
                        f"| {d} | `{name}` | learned/cal | {ler['mean']:.4f} | {ler['std']:.4f} |"
                    )
                if "governance_summary" in entry:
                    gov = entry["governance_summary"]
                    pval = gov["repeat0_res_cal_vs_cal_mcnemar_pvalue"]
                    lines.append(
                        f"\n- Governance (`d={d}`): strongest classical = "
                        f"`{gov['strongest_classical_name']}` "
                        f"({gov['strongest_classical_mean_ler']:.4f}); "
                        f"best neural/hybrid = `{gov['best_neural_or_hybrid_name']}` "
                        f"({gov['best_neural_or_hybrid_mean_ler']:.4f}); "
                        f"beats noise-aware classical = "
                        f"`{gov['neural_or_hybrid_beats_noise_aware_classical']}` "
                        f"(repeat-0 McNemar p={pval:.3e}).\n"
                    )
        sections_summary["hybrid_decoder"] = loaded["hybrid_decoder"]["panels"]

    markdown = "\n".join(lines) + "\n"
    manifest = {
        "runs_dir": str(runs_dir),
        "audit": audit,
        "sections_present": sorted(loaded.keys()),
        "sections_summary": sections_summary,
    }
    return markdown, manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("runs/summary_report.md"))
    args = parser.parse_args(argv)
    markdown, manifest = generate_summary_report(args.runs_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(markdown, encoding="utf-8")
    manifest_path = args.out.parent / "summary_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} and {manifest_path}")


if __name__ == "__main__":
    main()
