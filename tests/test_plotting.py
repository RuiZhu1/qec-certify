"""Unit tests for the reproducible plotting scripts in ``experiments/``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

EXPERIMENTS_DIR = Path(__file__).resolve().parents[1] / "experiments"
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

import build_all_figures  # noqa: E402
import plot_m4_mismatch_calibration  # noqa: E402
import plot_m4_window_streaming  # noqa: E402
import plot_m5_bounds_tightness  # noqa: E402
import plot_m6_hybrid_governance  # noqa: E402
import plot_qldpc_tradeoffs  # noqa: E402


def _assert_valid_image(path: Path, magic: bytes) -> None:
    assert path.is_file()
    raw = path.read_bytes()
    assert len(raw) > 1000
    assert raw.startswith(magic)


def _write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return path


def _make_window_fixtures(root: Path) -> tuple[Path, Path, Path]:
    delayed = _write_json(
        root / "m4_window_sweep" / "paired_analysis.json",
        {
            "method": "exact_two_sided_mcnemar",
            "rows": [
                {
                    "distance": 5,
                    "window_rounds": 2,
                    "decoder": "mwpm",
                    "shots": 1000,
                    "full_history_ler": 0.08,
                    "window_ler": 0.27,
                    "mcnemar_pvalue": 1e-40,
                    "p99_round_latency_ms": 0.03,
                },
                {
                    "distance": 5,
                    "window_rounds": 5,
                    "decoder": "mwpm",
                    "shots": 1000,
                    "full_history_ler": 0.08,
                    "window_ler": 0.08,
                    "mcnemar_pvalue": 1.0,
                    "p99_round_latency_ms": 0.05,
                },
            ],
        },
    )
    overlap = _write_json(
        root / "m4_overlapping_window_sweep" / "paired_analysis.json",
        {
            "method": "exact_two_sided_mcnemar",
            "rows": [
                {
                    "distance": 5,
                    "rounds": 5,
                    "window_rounds": 2,
                    "decoder": "mwpm",
                    "shots": 1000,
                    "full_history_ler": 0.08,
                    "window_ler": 0.12,
                    "mcnemar_pvalue": 1e-8,
                    "p99_round_latency_ms": 0.024,
                },
                {
                    "distance": 5,
                    "rounds": 5,
                    "window_rounds": 5,
                    "decoder": "mwpm",
                    "shots": 1000,
                    "full_history_ler": 0.08,
                    "window_ler": 0.08,
                    "mcnemar_pvalue": 1.0,
                    "p99_round_latency_ms": 0.044,
                },
            ],
        },
    )
    long_run = _write_json(
        root / "m4_overlapping_window_long" / "paired_analysis.json",
        {
            "method": "exact_two_sided_mcnemar",
            "rows": [
                {
                    "distance": 3,
                    "rounds": 9,
                    "window_rounds": 2,
                    "decoder": "mwpm",
                    "shots": 1000,
                    "full_history_ler": 0.04,
                    "window_ler": 0.075,
                    "mcnemar_pvalue": 1e-12,
                    "p99_round_latency_ms": 0.022,
                },
                {
                    "distance": 3,
                    "rounds": 9,
                    "window_rounds": 4,
                    "decoder": "mwpm",
                    "shots": 1000,
                    "full_history_ler": 0.04,
                    "window_ler": 0.04,
                    "mcnemar_pvalue": 0.72,
                    "p99_round_latency_ms": 0.018,
                },
                {
                    "distance": 3,
                    "rounds": 9,
                    "window_rounds": 9,
                    "decoder": "mwpm",
                    "shots": 1000,
                    "full_history_ler": 0.04,
                    "window_ler": 0.04,
                    "mcnemar_pvalue": 1.0,
                    "p99_round_latency_ms": 0.016,
                },
            ],
        },
    )
    return delayed, overlap, long_run


def test_plot_m4_window_streaming_renders_png_and_pdf(tmp_path: Path) -> None:
    delayed, overlap, long_run = _make_window_fixtures(tmp_path)
    out_png = tmp_path / "m4_win.png"
    out_pdf = tmp_path / "m4_win.pdf"
    plot_m4_window_streaming.main(
        [
            "--delayed",
            str(delayed),
            "--overlap",
            str(overlap),
            "--long",
            str(long_run),
            "--dpi",
            "120",
            "--out",
            str(out_png),
        ]
    )
    plot_m4_window_streaming.main(
        [
            "--delayed",
            str(delayed),
            "--overlap",
            str(overlap),
            "--long",
            str(long_run),
            "--out",
            str(out_pdf),
        ]
    )
    _assert_valid_image(out_png, b"\x89PNG")
    _assert_valid_image(out_pdf, b"%PDF-")


def test_plot_m4_mismatch_calibration_renders_png_and_pdf(tmp_path: Path) -> None:
    report = _write_json(
        tmp_path / "mismatch.json",
        {
            "git_commit": "deadbeef",
            "results": [
                {
                    "distance": d,
                    "rounds": d,
                    "priors": {
                        "uncalibrated": {
                            "calibration_shots": 0,
                            "dem_discrepancy": {"weight_mae": 0.50},
                        },
                        "channel_prior": {
                            "calibration_shots": 0,
                            "dem_discrepancy": {"weight_mae": 0.30},
                        },
                        "stale_prior": {
                            "calibration_shots": 0,
                            "dem_discrepancy": {"weight_mae": 0.25},
                        },
                        "empirical_1000": {
                            "calibration_shots": 1000,
                            "dem_discrepancy": {"weight_mae": 0.35},
                        },
                        "empirical_5000": {
                            "calibration_shots": 5000,
                            "dem_discrepancy": {"weight_mae": 0.20},
                        },
                        "oracle": {"calibration_shots": 0, "dem_discrepancy": {"weight_mae": 0.0}},
                    },
                    "decoders": {
                        "uncalibrated__mwpm": {"ler": 0.030, "ci_low": 0.025, "ci_high": 0.036},
                        "uncalibrated__mwpm_correlated": {
                            "ler": 0.028,
                            "ci_low": 0.023,
                            "ci_high": 0.034,
                        },
                        "channel_prior__mwpm_correlated": {
                            "ler": 0.024,
                            "ci_low": 0.020,
                            "ci_high": 0.029,
                        },
                        "stale_prior__mwpm_correlated": {
                            "ler": 0.025,
                            "ci_low": 0.021,
                            "ci_high": 0.030,
                        },
                        "empirical_1000__mwpm": {"ler": 0.027, "ci_low": 0.022, "ci_high": 0.033},
                        "empirical_1000__mwpm_correlated": {
                            "ler": 0.025,
                            "ci_low": 0.020,
                            "ci_high": 0.030,
                        },
                        "empirical_5000__mwpm": {"ler": 0.024, "ci_low": 0.020, "ci_high": 0.029},
                        "empirical_5000__mwpm_correlated": {
                            "ler": 0.022,
                            "ci_low": 0.018,
                            "ci_high": 0.027,
                        },
                        "oracle__mwpm_correlated": {
                            "ler": 0.022,
                            "ci_low": 0.018,
                            "ci_high": 0.027,
                        },
                    },
                }
                for d in (3, 5)
            ],
        },
    )
    out_png = tmp_path / "mismatch.png"
    out_pdf = tmp_path / "mismatch.pdf"
    plot_m4_mismatch_calibration.main([str(report), "--dpi", "120", "--out", str(out_png)])
    plot_m4_mismatch_calibration.main([str(report), "--out", str(out_pdf)])
    _assert_valid_image(out_png, b"\x89PNG")
    _assert_valid_image(out_pdf, b"%PDF-")


def test_plot_m5_bounds_tightness_handles_missing_refs_and_zero_ler(tmp_path: Path) -> None:
    report = _write_json(
        tmp_path / "bounds.json",
        {
            "git_commit": "deadbeef",
            "panels": {
                "repetition_crossover": [
                    {
                        "code": {"family": "repetition", "distance": 3},
                        "noise": {"model": "depolarizing", "p": 0.02},
                        "lower_bound": {
                            "value": 0.0005,
                            "coset_packing": {"lower_bound": 0.0005},
                            "dem_fano": {"lower_bound": 0.0},
                        },
                        "exact_ml_reference": {"ler": 0.0005},
                    },
                    {
                        "code": {"family": "repetition", "distance": 3},
                        "noise": {"model": "depolarizing", "p": 0.4},
                        "lower_bound": {
                            "value": 0.175,
                            "coset_packing": {"lower_bound": 0.175},
                            "dem_fano": {"lower_bound": 0.11},
                        },
                        "exact_ml_reference": {"ler": 0.175},
                    },
                ],
                "surface_code_capacity": [
                    {
                        "code": {"family": "rotated_surface", "distance": 3},
                        "noise": {"model": "depolarizing", "p": 0.01},
                        "lower_bound": {"value": 0.0002},
                        "exact_ml_reference": {"ler": 0.00065},
                        "achieved": {"decoder": "mwpm", "ler": 0.00078},
                        "optimality_gaps": {"analytic_lower_over_exact_ml": 0.30},
                    },
                    {
                        "code": {"family": "rotated_surface", "distance": 7},
                        "noise": {"model": "depolarizing", "p": 0.01},
                        "lower_bound": {"value": 4.5e-8},
                        "exact_ml_reference": {"ler": 0.0},
                        "achieved": {"decoder": "mwpm", "ler": 0.0},
                        "optimality_gaps": {"analytic_lower_over_exact_ml": None},
                    },
                ],
                "surface_circuit_level": [
                    {
                        "code": {"family": "rotated_surface", "distance": 3, "rounds": 3},
                        "noise": {"model": "circuit_level", "p": 0.005},
                        "lower_bound": {"value": 0.0015},
                        "achieved": {
                            "decoder": "mwpm_correlated",
                            "ler": 0.014,
                            "ci_low": 0.011,
                            "ci_high": 0.018,
                        },
                    }
                ],
                "qldpc_reference": [
                    {
                        "code": {
                            "family": "bivariate_bicycle",
                            "name": "bb144_d12_p0005",
                            "distance": 12,
                            "rounds": 12,
                        },
                        "noise": {"model": "circuit_level_reference", "p": 0.005},
                        "lower_bound": {"value": 4.1e-10},
                        "achieved": None,
                    }
                ],
            },
        },
    )
    out_png = tmp_path / "bounds.png"
    out_pdf = tmp_path / "bounds.pdf"
    plot_m5_bounds_tightness.main([str(report), "--dpi", "120", "--out", str(out_png)])
    plot_m5_bounds_tightness.main([str(report), "--out", str(out_pdf)])
    _assert_valid_image(out_png, b"\x89PNG")
    _assert_valid_image(out_pdf, b"%PDF-")


def test_plot_qldpc_tradeoffs_handles_zero_error_cells(tmp_path: Path) -> None:
    sweep = _write_json(
        tmp_path / "sweep.json",
        {
            "cells": [
                {
                    "experiment_seed": 1,
                    "report": {
                        "reference": {"p": 0.001},
                        "decoders": {
                            "relay_bp": {"num_errors": 0, "shots": 200, "ler": 0.0},
                            "bp_lsd": {"num_errors": 0, "shots": 200, "ler": 0.0},
                        },
                    },
                },
                {
                    "experiment_seed": 2,
                    "report": {
                        "reference": {"p": 0.005},
                        "decoders": {
                            "relay_bp": {"num_errors": 40, "shots": 200, "ler": 0.2},
                            "bp_lsd": {"num_errors": 100, "shots": 200, "ler": 0.5},
                        },
                    },
                },
            ]
        },
    )
    hardness = _write_json(
        tmp_path / "hardness.json",
        {
            "git_commit": "deadbeef",
            "decoders": {
                "relay_bp": {
                    "ler": 0.105,
                    "ci_low": 0.07,
                    "ci_high": 0.155,
                    "performance": {"mean_latency_ms": 1400.0, "p99_latency_ms": 6800.0},
                },
                "relay_bp_fallback": {
                    "ler": 0.085,
                    "ci_low": 0.054,
                    "ci_high": 0.132,
                    "performance": {"mean_latency_ms": 2030.0, "p99_latency_ms": 15300.0},
                },
                "relay_bp_predictive": {
                    "ler": 0.34,
                    "ci_low": 0.28,
                    "ci_high": 0.41,
                    "performance": {"mean_latency_ms": 3150.0, "p99_latency_ms": 13100.0},
                },
                "bp_lsd": {
                    "ler": 0.515,
                    "ci_low": 0.446,
                    "ci_high": 0.583,
                    "performance": {"mean_latency_ms": 4940.0, "p99_latency_ms": 20500.0},
                },
            },
        },
    )
    out_png = tmp_path / "qldpc.png"
    out_pdf = tmp_path / "qldpc.pdf"
    plot_qldpc_tradeoffs.main(
        ["--sweep", str(sweep), "--hardness", str(hardness), "--dpi", "120", "--out", str(out_png)]
    )
    plot_qldpc_tradeoffs.main(
        ["--sweep", str(sweep), "--hardness", str(hardness), "--out", str(out_pdf)]
    )
    _assert_valid_image(out_png, b"\x89PNG")
    _assert_valid_image(out_pdf, b"%PDF-")


def test_plot_m6_hybrid_governance_handles_outliers_and_optional_refs(tmp_path: Path) -> None:
    def _learned(mean: float, ovr: float | None = None) -> dict:
        entry = {
            "ler": {"mean": mean, "min": mean * 0.95, "max": mean * 1.05},
            "runs": [{"ci_low": mean * 0.85, "ci_high": min(1.0, mean * 1.15)}],
        }
        if ovr is not None:
            entry["override_rate"] = {"mean": ovr}
        return entry

    report = _write_json(
        tmp_path / "hybrid.json",
        {
            "git_commit": "deadbeef",
            "panels": {
                "correlated_code_capacity": [
                    {
                        "distance": 3,
                        "noise": {"model": "correlated", "p": 0.08, "correlation": 0.5},
                        "references": {
                            "mwpm": {"ler": 0.034, "ci_low": 0.030, "ci_high": 0.038},
                            "mwpm_correlated": {"ler": 0.038, "ci_low": 0.034, "ci_high": 0.042},
                            "ml_reference": {"ler": 0.028, "exact_ler": 0.030},
                        },
                        "learned": {
                            "lookup": _learned(0.030),
                            "mlp": _learned(0.0295),
                            "residual_mlp": _learned(0.0298, ovr=0.016),
                        },
                    }
                ],
                "circuit_level_mismatch": [
                    {
                        "distance": 5,
                        "rounds": 5,
                        "references": {
                            "uncalibrated_mwpm": {"ler": 0.027, "ci_low": 0.024, "ci_high": 0.030},
                            "uncalibrated_mwpm_correlated": {
                                "ler": 0.025,
                                "ci_low": 0.022,
                                "ci_high": 0.028,
                            },
                            "oracle_mwpm_correlated": {
                                "ler": 0.020,
                                "ci_low": 0.017,
                                "ci_high": 0.023,
                            },
                        },
                        "learned": {
                            "mlp": _learned(0.24),
                            "lookup": _learned(0.027),
                            "empirical_calibrated_mwpm_correlated": _learned(0.021),
                            "residual_on_calibrated": _learned(0.0212, ovr=0.002),
                        },
                    }
                ],
            },
        },
    )
    out_png = tmp_path / "hybrid.png"
    out_pdf = tmp_path / "hybrid.pdf"
    plot_m6_hybrid_governance.main([str(report), "--dpi", "120", "--out", str(out_png)])
    plot_m6_hybrid_governance.main([str(report), "--out", str(out_pdf)])
    _assert_valid_image(out_png, b"\x89PNG")
    _assert_valid_image(out_pdf, b"%PDF-")


def test_build_all_figures_partial_and_strict_modes(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    _make_window_fixtures(runs_dir)
    out_dir = tmp_path / "figs"

    build_all_figures.main(
        [
            "--runs-dir",
            str(runs_dir),
            "--out-dir",
            str(out_dir),
            "--formats",
            "png",
            "--dpi",
            "100",
        ]
    )
    manifest = json.loads((out_dir / "figures_manifest.json").read_text())
    statuses = {entry["stem"]: entry["status"] for entry in manifest["figures"]}
    assert statuses["fig4_m4_window_streaming"] == "rendered"
    assert statuses["fig1_m1_scaling"] == "skipped_missing_inputs"
    _assert_valid_image(out_dir / "fig4_m4_window_streaming.png", b"\x89PNG")

    with pytest.raises(SystemExit):
        build_all_figures.main(
            [
                "--runs-dir",
                str(runs_dir),
                "--out-dir",
                str(out_dir),
                "--formats",
                "png",
                "--strict",
            ]
        )
