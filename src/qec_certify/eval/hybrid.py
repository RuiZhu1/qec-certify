"""Evaluate hybrid residual neural decoders against noise-aware classical baselines.

Usage::

    python -m qec_certify.eval.hybrid --config configs/hybrid_decoder.yaml \
        --out runs/hybrid_decoder
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pymatching
import stim
import torch
from scipy.stats import binomtest

import qec_certify
from qec_certify.bounds import analytic_lower_bound
from qec_certify.codes import circuit_level_circuit, code_capacity_circuit, make_code
from qec_certify.decoders import (
    Decoder,
    ExactMLDecoder,
    LookupTableDecoder,
    MLPConfig,
    MLPDecoder,
    MWPMDecoder,
    ResidualMLPConfig,
    ResidualMLPDecoder,
    SweepMLDecoder,
)
from qec_certify.eval.metrics import benchmark_decoder, evaluate_decoder
from qec_certify.noise import (
    CircuitLevelNoise,
    calibrate_dem_from_syndromes,
    noise_grid,
)
from qec_certify.sim import SyndromeData, sample_syndromes
from qec_certify.utils import git_commit_hash, load_config, spawn_seeds, split_seeds


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def _mlp_config(cfg: dict[str, Any], seed: int) -> MLPConfig:
    fields = {k: v for k, v in cfg.items() if k != "type"}
    if "hidden_sizes" in fields:
        fields["hidden_sizes"] = tuple(fields["hidden_sizes"])
    return MLPConfig(**fields, seed=seed)


def _residual_config(cfg: dict[str, Any], seed: int) -> ResidualMLPConfig:
    fields = dict(cfg)
    if "hidden_sizes" in fields:
        fields["hidden_sizes"] = tuple(fields["hidden_sizes"])
    return ResidualMLPConfig(**fields, seed=seed)


def _paired_mcnemar(
    first_name: str,
    second_name: str,
    predictions: dict[str, np.ndarray],
    observable_flips: np.ndarray,
) -> dict[str, int | float]:
    first_wrong = np.any(predictions[first_name] != observable_flips, axis=1)
    second_wrong = np.any(predictions[second_name] != observable_flips, axis=1)
    first_better = int((~first_wrong & second_wrong).sum())
    second_better = int((first_wrong & ~second_wrong).sum())
    discordant = first_better + second_better
    return {
        f"{first_name}_correct_{second_name}_wrong": first_better,
        f"{first_name}_wrong_{second_name}_correct": second_better,
        "prediction_disagreements": int(
            np.any(predictions[first_name] != predictions[second_name], axis=1).sum()
        ),
        "mcnemar_pvalue": (
            float(binomtest(min(first_better, second_better), discordant, 0.5).pvalue)
            if discordant
            else 1.0
        ),
    }


def _aggregate_repeat_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "repeats": len(rows),
        "ler": _summary([float(row["ler"]) for row in rows]),
        "runs": rows,
    }
    if "fit_seconds" in rows[0]:
        out["fit_seconds"] = _summary([float(row["fit_seconds"]) for row in rows])
    if "parameter_count" in rows[0]:
        out["parameter_count"] = rows[0]["parameter_count"]
    if "hit_rate" in rows[0]:
        out["hit_rate"] = _summary([float(row["hit_rate"]) for row in rows])
    if "override_rate" in rows[0]:
        out["override_rate"] = _summary([float(row["override_rate"]) for row in rows])
    if "performance" in rows[0]:
        out["mean_latency_ms"] = _summary(
            [float(row["performance"]["mean_latency_ms"]) for row in rows]
        )
        out["p99_latency_ms"] = _summary(
            [float(row["performance"]["p99_latency_ms"]) for row in rows]
        )
    return out


def _evaluate_and_time(
    decoder: Decoder,
    test: SyndromeData,
    confidence: float,
    latency_shots: int,
    latency_warmup: int,
) -> tuple[dict[str, Any], np.ndarray]:
    pred = decoder.predict(test.detection_events)
    row = evaluate_decoder(decoder, test, confidence).to_dict()
    if hasattr(decoder, "parameter_count"):
        row["parameter_count"] = int(decoder.parameter_count)
    if isinstance(decoder, LookupTableDecoder):
        row["hit_rate"] = float(decoder.last_hit_rate)
    if isinstance(decoder, ResidualMLPDecoder):
        row["override_rate"] = float(decoder.last_override_rate)
    if latency_shots > 0:
        shots = min(latency_shots, test.shots)
        warmup = min(latency_warmup, shots)
        row["performance"] = benchmark_decoder(
            decoder, test.detection_events, shots=shots, warmup_shots=warmup
        ).to_dict()
    return row, pred


def _correlated_panel(
    cfg: dict[str, Any],
    base_seed: int,
    confidence: float,
) -> list[dict[str, Any]]:
    distances = [int(d) for d in cfg["distances"]]
    noise = noise_grid(cfg["noise"])[0]
    repeats = int(cfg["repeats"])
    train_shots = int(cfg["train_shots"])
    val_shots = int(cfg["val_shots"])
    test_shots = int(cfg["test_shots"])
    latency_shots = int(cfg.get("latency_shots", 0))
    latency_warmup = int(cfg.get("latency_warmup", 2))
    splits = split_seeds(base_seed)
    train_seeds = spawn_seeds(splits["train"], len(distances) * repeats)
    val_seeds = spawn_seeds(splits["val"], len(distances))
    test_seeds = spawn_seeds(splits["test"], len(distances))

    entries: list[dict[str, Any]] = []
    for idx, d in enumerate(distances):
        code = make_code("rotated_surface", d)
        circuit = code_capacity_circuit(code, noise)
        dem = circuit.detector_error_model()
        val = sample_syndromes(circuit, val_shots, val_seeds[idx])
        test = sample_syndromes(circuit, test_shots, test_seeds[idx])

        mwpm = MWPMDecoder.from_circuit(circuit)
        mwpm_corr = MWPMDecoder.from_circuit(circuit, correlated=True)
        ml_dec: Decoder = ExactMLDecoder(dem) if d == 3 else SweepMLDecoder.from_circuit(circuit)
        references: dict[str, Any] = {}
        repeat0_preds: dict[str, np.ndarray] = {}
        for ref_name, dec in [
            ("mwpm", mwpm),
            ("mwpm_correlated", mwpm_corr),
            ("ml_reference", ml_dec),
        ]:
            row, pred = _evaluate_and_time(dec, test, confidence, latency_shots, latency_warmup)
            if isinstance(dec, ExactMLDecoder):
                row["exact_ler"] = dec.optimal_logical_error_rate
            references[ref_name] = row
            repeat0_preds[ref_name] = pred

        learned_runs: dict[str, list[dict[str, Any]]] = {
            "lookup": [],
            "mlp": [],
            "residual_mlp": [],
        }
        for r in range(repeats):
            tr_seed = train_seeds[idx * repeats + r]
            train = sample_syndromes(circuit, train_shots, tr_seed)
            net_seed = base_seed + idx * 100 + r

            t0 = time.perf_counter()
            lookup = LookupTableDecoder(dem.num_detectors, dem.num_observables, mwpm).fit(train)
            l_fit = time.perf_counter() - t0
            l_row, l_pred = _evaluate_and_time(
                lookup, test, confidence, latency_shots, latency_warmup
            )
            l_row["fit_seconds"] = l_fit
            learned_runs["lookup"].append(l_row)

            t0 = time.perf_counter()
            mlp = MLPDecoder(
                dem.num_detectors,
                dem.num_observables,
                _mlp_config(cfg["mlp"], seed=net_seed),
            ).fit(train, val)
            m_fit = time.perf_counter() - t0
            m_row, m_pred = _evaluate_and_time(mlp, test, confidence, latency_shots, latency_warmup)
            m_row["fit_seconds"] = m_fit
            learned_runs["mlp"].append(m_row)

            t0 = time.perf_counter()
            res = ResidualMLPDecoder(
                mwpm, _residual_config(cfg["residual_mlp"], seed=net_seed)
            ).fit(train, val)
            r_fit = time.perf_counter() - t0
            r_row, r_pred = _evaluate_and_time(res, test, confidence, latency_shots, latency_warmup)
            r_row["fit_seconds"] = r_fit
            learned_runs["residual_mlp"].append(r_row)

            if r == 0:
                repeat0_preds["lookup"] = l_pred
                repeat0_preds["mlp"] = m_pred
                repeat0_preds["residual_mlp"] = r_pred

        comparisons = {
            f"{a}__vs__{b}": _paired_mcnemar(a, b, repeat0_preds, test.observable_flips)
            for a, b in [
                ("mwpm", "residual_mlp"),
                ("mwpm_correlated", "residual_mlp"),
                ("mlp", "residual_mlp"),
                ("lookup", "residual_mlp"),
                ("ml_reference", "residual_mlp"),
            ]
        }
        entries.append(
            {
                "distance": d,
                "noise": noise.parameters(),
                "lower_bound": analytic_lower_bound(dem),
                "references": references,
                "learned": {k: _aggregate_repeat_rows(v) for k, v in learned_runs.items()},
                "repeat0_pairwise_comparisons": comparisons,
            }
        )
        print(
            f"[hybrid:correlated] d={d} MWPM={references['mwpm']['ler']:.4f} "
            f"ResMLP={entries[-1]['learned']['residual_mlp']['ler']['mean']:.4f} "
            f"ML={references['ml_reference']['ler']:.4f}",
            file=sys.stderr,
            flush=True,
        )
    return entries


def _circuit_mismatch_panel(
    cfg: dict[str, Any],
    base_seed: int,
    confidence: float,
) -> list[dict[str, Any]]:
    distances = [int(d) for d in cfg["distances"]]
    repeats = int(cfg["repeats"])
    train_shots = int(cfg["train_shots"])
    val_shots = int(cfg["val_shots"])
    test_shots = int(cfg["test_shots"])
    prior_shots = float(cfg.get("prior_shots", 200.0))
    latency_shots = int(cfg.get("latency_shots", 0))
    latency_warmup = int(cfg.get("latency_warmup", 2))
    splits = split_seeds(base_seed)
    train_seeds = spawn_seeds(splits["train"], len(distances) * repeats)
    val_seeds = spawn_seeds(splits["val"], len(distances))
    test_seeds = spawn_seeds(splits["test"], len(distances))

    entries: list[dict[str, Any]] = []
    for idx, d in enumerate(distances):
        code = make_code("rotated_surface", d)
        noise_cfg = dict(cfg["true_noise"])
        noise_cfg["noise_seed"] = int(noise_cfg.get("noise_seed", 0)) + d
        true_noise = CircuitLevelNoise(**noise_cfg)
        true_circ = circuit_level_circuit(code, true_noise, rounds=d)
        true_dem = true_circ.detector_error_model(decompose_errors=True)
        uncal_dem = circuit_level_circuit(
            code, CircuitLevelNoise(p=float(cfg["assumed_uniform_p"])), rounds=d
        ).detector_error_model(decompose_errors=True)

        val = sample_syndromes(true_circ, val_shots, val_seeds[idx])
        test = sample_syndromes(true_circ, test_shots, test_seeds[idx])

        uncal_mwpm = MWPMDecoder(uncal_dem)
        uncal_corr = MWPMDecoder(uncal_dem, correlated=True)
        oracle_corr = MWPMDecoder(true_dem, correlated=True)

        references: dict[str, Any] = {}
        repeat0_preds: dict[str, np.ndarray] = {}
        for ref_name, dec in [
            ("uncalibrated_mwpm", uncal_mwpm),
            ("uncalibrated_mwpm_correlated", uncal_corr),
            ("oracle_mwpm_correlated", oracle_corr),
        ]:
            row, pred = _evaluate_and_time(dec, test, confidence, latency_shots, latency_warmup)
            references[ref_name] = row
            repeat0_preds[ref_name] = pred

        learned_runs: dict[str, list[dict[str, Any]]] = {
            "empirical_calibrated_mwpm_correlated": [],
            "lookup": [],
            "mlp": [],
            "residual_on_uncalibrated": [],
            "residual_on_calibrated": [],
        }
        for r in range(repeats):
            tr_seed = train_seeds[idx * repeats + r]
            train = sample_syndromes(true_circ, train_shots, tr_seed)
            net_seed = base_seed + idx * 100 + r

            t0 = time.perf_counter()
            cal_dem = calibrate_dem_from_syndromes(
                uncal_dem, train.detection_events, prior_shots=prior_shots
            )
            cal_dec = MWPMDecoder(cal_dem, correlated=True)
            c_fit = time.perf_counter() - t0
            c_row, c_pred = _evaluate_and_time(
                cal_dec, test, confidence, latency_shots, latency_warmup
            )
            c_row["fit_seconds"] = c_fit
            learned_runs["empirical_calibrated_mwpm_correlated"].append(c_row)

            t0 = time.perf_counter()
            lookup = LookupTableDecoder(
                true_dem.num_detectors, true_dem.num_observables, uncal_mwpm
            ).fit(train)
            l_fit = time.perf_counter() - t0
            l_row, l_pred = _evaluate_and_time(
                lookup, test, confidence, latency_shots, latency_warmup
            )
            l_row["fit_seconds"] = l_fit
            learned_runs["lookup"].append(l_row)

            t0 = time.perf_counter()
            mlp = MLPDecoder(
                true_dem.num_detectors,
                true_dem.num_observables,
                _mlp_config(cfg["mlp"], seed=net_seed),
            ).fit(train, val)
            m_fit = time.perf_counter() - t0
            m_row, m_pred = _evaluate_and_time(mlp, test, confidence, latency_shots, latency_warmup)
            m_row["fit_seconds"] = m_fit
            learned_runs["mlp"].append(m_row)

            t0 = time.perf_counter()
            res_uncal = ResidualMLPDecoder(
                uncal_mwpm, _residual_config(cfg["residual_mlp"], seed=net_seed)
            ).fit(train, val)
            ru_fit = time.perf_counter() - t0
            ru_row, ru_pred = _evaluate_and_time(
                res_uncal, test, confidence, latency_shots, latency_warmup
            )
            ru_row["fit_seconds"] = ru_fit
            learned_runs["residual_on_uncalibrated"].append(ru_row)

            t0 = time.perf_counter()
            res_cal = ResidualMLPDecoder(
                cal_dec, _residual_config(cfg["residual_mlp"], seed=net_seed)
            ).fit(train, val)
            rc_fit = time.perf_counter() - t0
            rc_row, rc_pred = _evaluate_and_time(
                res_cal, test, confidence, latency_shots, latency_warmup
            )
            rc_row["fit_seconds"] = rc_fit
            learned_runs["residual_on_calibrated"].append(rc_row)

            if r == 0:
                repeat0_preds["empirical_calibrated_mwpm_correlated"] = c_pred
                repeat0_preds["lookup"] = l_pred
                repeat0_preds["mlp"] = m_pred
                repeat0_preds["residual_on_uncalibrated"] = ru_pred
                repeat0_preds["residual_on_calibrated"] = rc_pred

        comparisons = {
            f"{a}__vs__{b}": _paired_mcnemar(a, b, repeat0_preds, test.observable_flips)
            for a, b in [
                ("uncalibrated_mwpm", "empirical_calibrated_mwpm_correlated"),
                ("uncalibrated_mwpm", "residual_on_uncalibrated"),
                ("empirical_calibrated_mwpm_correlated", "residual_on_uncalibrated"),
                ("empirical_calibrated_mwpm_correlated", "residual_on_calibrated"),
                ("oracle_mwpm_correlated", "empirical_calibrated_mwpm_correlated"),
                ("oracle_mwpm_correlated", "residual_on_calibrated"),
                ("empirical_calibrated_mwpm_correlated", "mlp"),
            ]
        }

        learned_agg = {k: _aggregate_repeat_rows(v) for k, v in learned_runs.items()}
        cal_mean = learned_agg["empirical_calibrated_mwpm_correlated"]["ler"]["mean"]
        res_cal_mean = learned_agg["residual_on_calibrated"]["ler"]["mean"]
        res_uncal_mean = learned_agg["residual_on_uncalibrated"]["ler"]["mean"]
        mlp_mean = learned_agg["mlp"]["ler"]["mean"]
        gov = {
            "strongest_classical_name": "empirical_calibrated_mwpm_correlated",
            "strongest_classical_mean_ler": cal_mean,
            "best_neural_or_hybrid_name": min(
                ("mlp", "residual_on_uncalibrated", "residual_on_calibrated"),
                key=lambda k: learned_agg[k]["ler"]["mean"],
            ),
            "best_neural_or_hybrid_mean_ler": min(mlp_mean, res_uncal_mean, res_cal_mean),
            "neural_or_hybrid_beats_noise_aware_classical": (
                min(mlp_mean, res_uncal_mean, res_cal_mean) < cal_mean
            ),
            "repeat0_res_cal_vs_cal_mcnemar_pvalue": comparisons[
                "empirical_calibrated_mwpm_correlated__vs__residual_on_calibrated"
            ]["mcnemar_pvalue"],
        }
        entries.append(
            {
                "distance": d,
                "rounds": d,
                "true_noise": true_noise.parameters(),
                "lower_bound": analytic_lower_bound(true_dem),
                "references": references,
                "learned": learned_agg,
                "repeat0_pairwise_comparisons": comparisons,
                "governance_summary": gov,
            }
        )
        print(
            f"[hybrid:mismatch] d={d} uncal={references['uncalibrated_mwpm']['ler']:.4f} "
            f"emp_cal={cal_mean:.4f} res_cal={res_cal_mean:.4f} "
            f"oracle={references['oracle_mwpm_correlated']['ler']:.4f}",
            file=sys.stderr,
            flush=True,
        )
    return entries


def run_hybrid_experiment(config: dict[str, Any]) -> dict[str, Any]:
    """Evaluate raw MLP vs ResidualMLP vs noise-aware classical baselines."""
    seeds = spawn_seeds(int(config["seed"]), 2)
    confidence = float(config.get("confidence", 0.95))
    panels: dict[str, Any] = {}
    if "correlated_code_capacity" in config:
        panels["correlated_code_capacity"] = _correlated_panel(
            config["correlated_code_capacity"], seeds[0], confidence
        )
    if "circuit_level_mismatch" in config:
        panels["circuit_level_mismatch"] = _circuit_mismatch_panel(
            config["circuit_level_mismatch"], seeds[1], confidence
        )
    return {
        "config": config,
        "git_commit": git_commit_hash(),
        "versions": {
            "qec_certify": qec_certify.__version__,
            "stim": stim.__version__,
            "pymatching": pymatching.__version__,
            "torch": torch.__version__,
        },
        "panels": panels,
    }


def format_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    for panel, entries in report["panels"].items():
        lines.append(f"=== {panel} ===")
        for entry in entries:
            d = entry["distance"]
            lines.append(f"distance={d}")
            for name, row in entry["references"].items():
                lines.append(f"  ref  {name:<36} LER={row['ler']:.4f}")
            for name, agg in entry["learned"].items():
                ler = agg["ler"]
                lines.append(f"  lrn  {name:<36} LER={ler['mean']:.4f} +- {ler['std']:.4f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    report = run_hybrid_experiment(load_config(args.config))
    print(format_report(report))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "hybrid.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
