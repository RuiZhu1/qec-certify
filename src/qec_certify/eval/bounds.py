"""Benchmark analytic optimality bounds against exact ML and practical decoders.

Usage::

    python -m qec_certify.eval.bounds --config configs/bounds_benchmark.yaml \
        --out runs/bounds_benchmark
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import stim

import qec_certify
from qec_certify.bounds import build_certificate, code_capacity_hashing_reference
from qec_certify.codes import (
    circuit_level_circuit,
    code_capacity_circuit,
    load_reference_circuit,
    make_code,
)
from qec_certify.decoders import (
    BPLSDDecoder,
    ExactMLDecoder,
    MWPMDecoder,
    RelayBPDecoder,
    SweepMLDecoder,
)
from qec_certify.eval.exact import exact_logical_error_rate
from qec_certify.eval.metrics import evaluate_decoder
from qec_certify.noise import CircuitLevelNoise, make_noise, noise_grid
from qec_certify.sim import sample_syndromes
from qec_certify.utils import git_commit_hash, load_config, spawn_seeds, split_seeds


def _repetition_panel(cfg: dict[str, Any], max_blocks: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for d in [int(x) for x in cfg["distances"]]:
        code = make_code("repetition", d)
        for p in [float(x) for x in cfg["p"]]:
            noise = make_noise("depolarizing", p)
            circuit = code_capacity_circuit(code, noise)
            dem = circuit.detector_error_model()
            ml = ExactMLDecoder(dem)
            mwpm = MWPMDecoder.from_circuit(circuit)
            mwpm_exact = exact_logical_error_rate(mwpm, dem)
            cert = build_certificate(
                dem=dem,
                code_info={"family": "repetition", "distance": d},
                noise_info=noise.parameters(),
                decoder_name="mwpm",
                achieved_ler=mwpm_exact,
                achieved_kind="exact",
                exact_ml_ler=ml.optimal_logical_error_rate,
                exact_ml_kind="exact_full_table",
                max_blocks=max_blocks,
            )
            cert["hashing_reference"] = code_capacity_hashing_reference(code, noise)
            rows.append(cert)
    return rows


def _surface_code_capacity_panel(
    cfg: dict[str, Any],
    base_seed: int,
    confidence: float,
    max_blocks: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    depol_cases = [
        (int(d), make_noise("depolarizing", float(p))) for d in cfg["distances"] for p in cfg["p"]
    ]
    structured_cases = [
        (int(item["distance"]), noise)
        for item in cfg.get("structured", [])
        for noise in noise_grid(item["noise"])
    ]
    all_cases = depol_cases + structured_cases
    seeds = spawn_seeds(base_seed, len(all_cases))
    d5_shots = int(cfg.get("d5_shots", 5000))
    d7_shots = int(cfg.get("d7_shots", 2000))

    for (d, noise), shot_seed in zip(all_cases, seeds, strict=True):
        code = make_code("rotated_surface", d)
        circuit = code_capacity_circuit(code, noise)
        dem = circuit.detector_error_model()
        if d == 3:
            ml = ExactMLDecoder(dem)
            mwpm = MWPMDecoder.from_circuit(circuit)
            mwpm_ler = exact_logical_error_rate(mwpm, dem)
            cert = build_certificate(
                dem=dem,
                code_info={"family": "rotated_surface", "distance": d},
                noise_info=noise.parameters(),
                decoder_name="mwpm",
                achieved_ler=mwpm_ler,
                achieved_kind="exact",
                exact_ml_ler=ml.optimal_logical_error_rate,
                exact_ml_kind="exact_full_table",
                max_blocks=max_blocks,
            )
        elif d == 5:
            ml = ExactMLDecoder(dem)
            data = sample_syndromes(circuit, d5_shots, shot_seed)
            mwpm_res = evaluate_decoder(MWPMDecoder.from_circuit(circuit), data, confidence)
            cert = build_certificate(
                dem=dem,
                code_info={"family": "rotated_surface", "distance": d},
                noise_info=noise.parameters(),
                decoder_name="mwpm",
                achieved_ler=mwpm_res.ler,
                achieved_kind="sampled",
                achieved_ci=(mwpm_res.ci_low, mwpm_res.ci_high),
                exact_ml_ler=ml.optimal_logical_error_rate,
                exact_ml_kind="exact_full_table",
                max_blocks=max_blocks,
            )
            cert["achieved"]["shots"] = d5_shots
        else:
            data = sample_syndromes(circuit, d7_shots, shot_seed)
            sweep_res = evaluate_decoder(SweepMLDecoder.from_circuit(circuit), data, confidence)
            mwpm_res = evaluate_decoder(MWPMDecoder.from_circuit(circuit), data, confidence)
            cert = build_certificate(
                dem=dem,
                code_info={"family": "rotated_surface", "distance": d},
                noise_info=noise.parameters(),
                decoder_name="mwpm",
                achieved_ler=mwpm_res.ler,
                achieved_kind="sampled",
                achieved_ci=(mwpm_res.ci_low, mwpm_res.ci_high),
                exact_ml_ler=sweep_res.ler,
                exact_ml_kind="sampled_exact_ml_decoder",
                max_blocks=max_blocks,
            )
            cert["exact_ml_reference"].update(
                {"shots": d7_shots, "ci_low": sweep_res.ci_low, "ci_high": sweep_res.ci_high}
            )
            cert["achieved"]["shots"] = d7_shots
        cert["hashing_reference"] = code_capacity_hashing_reference(code, noise)
        rows.append(cert)
    return rows


def _surface_circuit_panel(
    cfg: dict[str, Any],
    base_seed: int,
    confidence: float,
    max_blocks: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    distances = [int(d) for d in cfg["distances"]]
    p = float(cfg["p"])
    shots = int(cfg["shots"])
    seeds = spawn_seeds(base_seed, len(distances))
    for d, shot_seed in zip(distances, seeds, strict=True):
        code = make_code("rotated_surface", d)
        noise = CircuitLevelNoise(p=p)
        circuit = circuit_level_circuit(code, noise, rounds=d)
        dem = circuit.detector_error_model()
        data = sample_syndromes(circuit, shots, shot_seed)
        res = evaluate_decoder(MWPMDecoder.from_circuit(circuit, correlated=True), data, confidence)
        cert = build_certificate(
            dem=dem,
            code_info={"family": "rotated_surface", "distance": d, "rounds": d},
            noise_info=noise.parameters(),
            decoder_name="mwpm_correlated",
            achieved_ler=res.ler,
            achieved_kind="sampled",
            achieved_ci=(res.ci_low, res.ci_high),
            max_blocks=max_blocks,
        )
        cert["achieved"]["shots"] = shots
        rows.append(cert)
    return rows


def _qldpc_panel(
    cfg: dict[str, Any],
    base_seed: int,
    confidence: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    entries = cfg["circuits"]
    seeds = spawn_seeds(base_seed, len(entries))
    for item, shot_seed in zip(entries, seeds, strict=True):
        name = str(item["reference_circuit"])
        shots = int(item.get("shots", 0))
        max_blocks = int(item.get("max_blocks", 64))
        circuit, reference = load_reference_circuit(name)
        dem = circuit.detector_error_model()
        code_info = {
            "family": "bivariate_bicycle",
            "name": name,
            "n": reference["n"],
            "k": reference["k"],
            "distance": reference["distance"],
            "rounds": reference["rounds"],
        }
        noise_info = {"model": "circuit_level_reference", "p": reference["p"]}
        t0 = time.perf_counter()
        if shots <= 0:
            cert = build_certificate(
                dem=dem,
                code_info=code_info,
                noise_info=noise_info,
                max_blocks=max_blocks,
            )
            cert["bound_seconds"] = time.perf_counter() - t0
            rows.append(cert)
            continue

        data = sample_syndromes(circuit, shots, shot_seed)
        bplsd_res = evaluate_decoder(
            BPLSDDecoder.from_circuit(circuit, **item.get("bp_lsd", {})), data, confidence
        )
        relay_opts = dict(item.get("relay_bp", {}))
        if "gamma_dist_interval" in relay_opts:
            relay_opts["gamma_dist_interval"] = tuple(relay_opts["gamma_dist_interval"])
        relay_opts.setdefault("seed", shot_seed)
        relay_res = evaluate_decoder(
            RelayBPDecoder.from_circuit(circuit, **relay_opts), data, confidence
        )
        cert = build_certificate(
            dem=dem,
            code_info=code_info,
            noise_info=noise_info,
            decoder_name="relay_bp",
            achieved_ler=relay_res.ler,
            achieved_kind="sampled",
            achieved_ci=(relay_res.ci_low, relay_res.ci_high),
            max_blocks=max_blocks,
        )
        cert["achieved"]["shots"] = shots
        cert["bp_lsd_baseline"] = {**bplsd_res.to_dict(), "decoder": "bp_lsd"}
        cert["bound_seconds"] = time.perf_counter() - t0
        rows.append(cert)
    return rows


def run_bounds_benchmark(config: dict[str, Any]) -> dict[str, Any]:
    """Run all Tier-2 analytic bound tightness and certificate benchmark panels."""
    seeds = spawn_seeds(split_seeds(int(config["seed"]))["test"], 3)
    confidence = float(config.get("confidence", 0.95))
    max_blocks = int(config.get("max_blocks", 96))

    panels: dict[str, Any] = {}
    if "repetition_crossover" in config:
        panels["repetition_crossover"] = _repetition_panel(
            config["repetition_crossover"], max_blocks
        )
        print("[bounds] finished repetition_crossover", file=sys.stderr, flush=True)
    if "surface_code_capacity" in config:
        panels["surface_code_capacity"] = _surface_code_capacity_panel(
            config["surface_code_capacity"], seeds[0], confidence, max_blocks
        )
        print("[bounds] finished surface_code_capacity", file=sys.stderr, flush=True)
    if "surface_circuit_level" in config:
        panels["surface_circuit_level"] = _surface_circuit_panel(
            config["surface_circuit_level"], seeds[1], confidence, max_blocks
        )
        print("[bounds] finished surface_circuit_level", file=sys.stderr, flush=True)
    if "qldpc_reference" in config:
        panels["qldpc_reference"] = _qldpc_panel(config["qldpc_reference"], seeds[2], confidence)
        print("[bounds] finished qldpc_reference", file=sys.stderr, flush=True)

    return {
        "config": config,
        "git_commit": git_commit_hash(),
        "versions": {
            "qec_certify": qec_certify.__version__,
            "stim": stim.__version__,
        },
        "panels": panels,
    }


def format_report(report: dict[str, Any]) -> str:
    lines = [
        f"{'panel':<21} {'code':<16} {'p':<7} {'analytic_LB':<13} {'source':<14} ML_or_achieved"
    ]
    for panel, rows in report["panels"].items():
        for cert in rows:
            code = cert["code"]
            code_label = f"{code.get('name', code['family'])}_d{code['distance']}"
            lb = cert["lower_bound"]
            p = cert["noise"].get("p", 0.0)
            ref = (
                f"ML={cert['exact_ml_reference']['ler']:.3e}"
                if "exact_ml_reference" in cert
                else (
                    f"{cert['achieved']['decoder']}={cert['achieved']['ler']:.3e}"
                    if "achieved" in cert
                    else "-"
                )
            )
            lines.append(
                f"{panel:<21} {code_label:<16} {p:<7g} {lb['value']:.4e}   "
                f"{lb['tightest_source']:<13}  {ref}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    report = run_bounds_benchmark(load_config(args.config))
    print(format_report(report))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "bounds.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
