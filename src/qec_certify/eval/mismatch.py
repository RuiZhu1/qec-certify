"""Evaluate surface-code circuit-level noise mismatch and syndrome-based DEM calibration.

Usage::

    python -m qec_certify.eval.mismatch --config configs/circuit_mismatch.yaml \
        --out runs/circuit_mismatch
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pymatching
import stim
from scipy.stats import binomtest

import qec_certify
from qec_certify.codes import circuit_level_circuit, make_code
from qec_certify.decoders import MWPMDecoder
from qec_certify.eval.metrics import logical_error_rate
from qec_certify.noise import CircuitLevelNoise, calibrate_dem_from_syndromes, dem_edge_discrepancy
from qec_certify.sim import sample_syndromes
from qec_certify.utils import git_commit_hash, load_config, spawn_seeds, split_seeds


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else [value]


def _rounds(config: dict[str, Any], distance: int) -> int:
    rounds = config["rounds"]
    if not isinstance(rounds, dict):
        return int(rounds)
    return int(rounds[distance] if distance in rounds else rounds[str(distance)])


def _shots(config: dict[str, Any], distance: int) -> int:
    shots = config["shots"]
    if not isinstance(shots, dict):
        return int(shots)
    return int(shots[distance] if distance in shots else shots[str(distance)])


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


def _evaluate_distance(
    config: dict[str, Any],
    distance: int,
    *,
    cal_seeds: list[int],
    test_seed: int,
) -> dict[str, Any]:
    code = make_code(config["code"]["family"], distance)
    basis = config.get("memory_basis", "Z")
    rounds = _rounds(config, distance)
    test_shots = _shots(config, distance)
    confidence = float(config.get("confidence", 0.95))
    prior_shots = float(config.get("prior_shots", 200.0))

    true_noise_cfg = dict(config["true_noise"])
    if bool(config.get("offset_noise_seed_by_distance", True)):
        true_noise_cfg["noise_seed"] = int(true_noise_cfg.get("noise_seed", 0)) + distance
    true_noise = CircuitLevelNoise(**true_noise_cfg)

    uniform_noise = CircuitLevelNoise(p=float(config["assumed_uniform_p"]))
    channel_noise = CircuitLevelNoise(
        p=true_noise.p,
        after_clifford_depolarization=true_noise.after_clifford_depolarization,
        before_round_data_depolarization=true_noise.before_round_data_depolarization,
        before_measure_flip_probability=true_noise.before_measure_flip_probability,
        after_reset_flip_probability=true_noise.after_reset_flip_probability,
    )
    stale_noise = CircuitLevelNoise(
        p=true_noise.p,
        after_clifford_depolarization=true_noise.after_clifford_depolarization,
        before_round_data_depolarization=true_noise.before_round_data_depolarization,
        before_measure_flip_probability=true_noise.before_measure_flip_probability,
        after_reset_flip_probability=true_noise.after_reset_flip_probability,
        heterogeneity=true_noise.heterogeneity,
        drift=0.0,
        noise_seed=true_noise.noise_seed,
    )

    true_circuit = circuit_level_circuit(code, true_noise, rounds, basis)
    oracle_dem = true_circuit.detector_error_model(decompose_errors=True)
    uniform_dem = circuit_level_circuit(code, uniform_noise, rounds, basis).detector_error_model(
        decompose_errors=True
    )
    channel_dem = circuit_level_circuit(code, channel_noise, rounds, basis).detector_error_model(
        decompose_errors=True
    )
    stale_dem = circuit_level_circuit(code, stale_noise, rounds, basis).detector_error_model(
        decompose_errors=True
    )

    priors: list[tuple[str, stim.DetectorErrorModel, dict[str, Any]]] = [
        ("uncalibrated", uniform_dem, {"calibration_shots": 0, "calibration_seconds": 0.0}),
        ("channel_prior", channel_dem, {"calibration_shots": 0, "calibration_seconds": 0.0}),
        ("stale_prior", stale_dem, {"calibration_shots": 0, "calibration_seconds": 0.0}),
    ]

    cal_shot_counts = [int(n) for n in config["calibration_shots"]]
    for n_cal, cal_seed in zip(cal_shot_counts, cal_seeds, strict=True):
        cal_data = sample_syndromes(true_circuit, n_cal, cal_seed)
        t0 = time.perf_counter()
        emp_dem = calibrate_dem_from_syndromes(
            uniform_dem, cal_data.detection_events, prior_shots=prior_shots
        )
        cal_seconds = time.perf_counter() - t0
        priors.append(
            (
                f"empirical_{n_cal}",
                emp_dem,
                {
                    "calibration_shots": n_cal,
                    "calibration_seed": cal_seed,
                    "calibration_seconds": cal_seconds,
                },
            )
        )
    priors.append(("oracle", oracle_dem, {"calibration_shots": 0, "calibration_seconds": 0.0}))

    test_data = sample_syndromes(true_circuit, test_shots, test_seed)
    prior_summaries: dict[str, Any] = {}
    decoder_rows: dict[str, Any] = {}
    predictions: dict[str, np.ndarray] = {}

    for prior_name, dem, meta in priors:
        prior_summaries[prior_name] = {
            **meta,
            "dem_discrepancy": dem_edge_discrepancy(oracle_dem, dem),
        }
        for corr_name, correlated in [("mwpm", False), ("mwpm_correlated", True)]:
            key = f"{prior_name}__{corr_name}"
            pred = MWPMDecoder(dem, correlated=correlated).predict(test_data.detection_events)
            predictions[key] = pred
            row = logical_error_rate(pred, test_data.observable_flips, confidence).to_dict()
            row["prior"] = prior_name
            row["decoder"] = corr_name
            row["per_round_model"] = "independent_equal_hazard"
            for field in ("ler", "ci_low", "ci_high"):
                out_key = "ler_per_round" if field == "ler" else f"ler_per_round_{field}"
                row[out_key] = 1.0 - (1.0 - row[field]) ** (1.0 / rounds)
            decoder_rows[key] = row

    comparisons: dict[str, Any] = {}
    anchors = ("uncalibrated__mwpm", "uncalibrated__mwpm_correlated", "oracle__mwpm_correlated")
    for anchor in anchors:
        for cand in decoder_rows:
            if cand == anchor:
                continue
            pair = f"{anchor}__vs__{cand}"
            if pair not in comparisons and f"{cand}__vs__{anchor}" not in comparisons:
                comparisons[pair] = _paired_mcnemar(
                    anchor, cand, predictions, test_data.observable_flips
                )

    print(
        f"[{config.get('name', 'mismatch')}] d={distance} R={rounds} shots={test_shots}: "
        f"uncal={decoder_rows['uncalibrated__mwpm']['ler']:.4f}, "
        f"oracle_corr={decoder_rows['oracle__mwpm_correlated']['ler']:.4f}",
        file=sys.stderr,
        flush=True,
    )
    return {
        "distance": distance,
        "rounds": rounds,
        "test_seed": test_seed,
        "true_noise": true_noise.parameters(),
        "priors": prior_summaries,
        "decoders": decoder_rows,
        "pairwise_comparisons": comparisons,
    }


def run_mismatch_experiment(config: dict[str, Any]) -> dict[str, Any]:
    """Run circuit-level noise-mismatch and empirical DEM-calibration benchmarks."""
    distances = [int(d) for d in _as_list(config["code"]["distance"])]
    cal_counts = [int(n) for n in config["calibration_shots"]]
    seeds = split_seeds(int(config["seed"]))
    test_seeds = spawn_seeds(seeds["test"], len(distances))
    cal_seeds = spawn_seeds(seeds["train"], len(distances) * len(cal_counts))

    results = []
    for idx, distance in enumerate(distances):
        start = idx * len(cal_counts)
        results.append(
            _evaluate_distance(
                config,
                distance,
                cal_seeds=cal_seeds[start : start + len(cal_counts)],
                test_seed=test_seeds[idx],
            )
        )
    return {
        "config": config,
        "git_commit": git_commit_hash(),
        "versions": {
            "qec_certify": qec_certify.__version__,
            "stim": stim.__version__,
            "pymatching": pymatching.__version__,
        },
        "results": results,
    }


def format_report(report: dict[str, Any]) -> str:
    lines = [" d   prior            decoder          errors/shots      LER         weight_MAE"]
    for entry in report["results"]:
        d = entry["distance"]
        for row in entry["decoders"].values():
            prior = row["prior"]
            mae = entry["priors"][prior]["dem_discrepancy"]["weight_mae"]
            mae_str = f"{mae:.4f}" if mae is not None else "-"
            lines.append(
                f"{d:>2}  {prior:<15}  {row['decoder']:<15}  "
                f"{row['num_errors']:>5}/{row['shots']:<6}  "
                f"{row['ler']:.4f}      {mae_str}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    report = run_mismatch_experiment(load_config(args.config))
    print(format_report(report))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "mismatch.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
