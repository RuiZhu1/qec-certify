"""Train a hardness model and evaluate predictive fallback on a fresh independent seed.

Usage::

    python -m qec_certify.eval.hardness_predict \
        --config configs/qldpc_hardness_predict.yaml --out runs/qldpc_hardness_predict
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from qec_certify.codes import load_reference_circuit
from qec_certify.decoders import (
    BPLSDDecoder,
    Decoder,
    FailureFallbackDecoder,
    PredictiveFallbackDecoder,
    RelayBPDecoder,
)
from qec_certify.eval.hardness import FEATURE_NAMES, shot_hardness_features
from qec_certify.eval.hardness_model import (
    calibrate_threshold,
    evaluate_hardness_model,
    report_features,
    train_hardness_model,
)
from qec_certify.eval.metrics import PerformanceResult, benchmark_decoder, logical_error_rate
from qec_certify.eval.qldpc import _make_decoder, _pairwise_comparisons, decoder_diagnostics
from qec_certify.sim import sample_syndromes
from qec_certify.utils import git_commit_hash, load_config, split_seeds


def _predict_and_time_all_shots(
    decoder: Decoder,
    detection_events: np.ndarray,
    *,
    warmup_shots: int,
) -> tuple[np.ndarray, dict[str, float | int], dict[str, float | int | str]]:
    """Run batch-of-one prediction across all shots once, collecting diagnostics and timings."""
    dets = np.asarray(detection_events)
    shots = len(dets)
    for _ in range(warmup_shots):
        decoder.predict(dets[:1])

    predictions = np.empty((shots, decoder.num_observables), dtype=bool)
    latencies_ms = np.empty(shots, dtype=np.float64)

    has_hybrid = isinstance(decoder, FailureFallbackDecoder) or hasattr(
        decoder, "last_primary_success"
    )
    has_predictive = hasattr(decoder, "last_primary_attempted")
    is_relay = isinstance(decoder, RelayBPDecoder)

    primary_success = np.zeros(shots, dtype=bool)
    iterations = np.zeros(shots, dtype=np.int64)
    fallback_mask = np.zeros(shots, dtype=bool)
    final_success = np.ones(shots, dtype=bool)
    primary_attempted = np.ones(shots, dtype=bool)
    preemptive_mask = np.zeros(shots, dtype=bool)

    start = time.perf_counter()
    for k in range(shots):
        shot_start = time.perf_counter()
        predictions[k] = decoder.predict(dets[k : k + 1])[0]
        latencies_ms[k] = (time.perf_counter() - shot_start) * 1e3
        if has_hybrid:
            primary_success[k] = bool(decoder.last_primary_success[0])
            iterations[k] = int(decoder.last_decode_iterations[0])
            fallback_mask[k] = bool(decoder.last_fallback[0])
            final_success[k] = bool(decoder.last_final_success[0])
            if has_predictive:
                primary_attempted[k] = bool(decoder.last_primary_attempted[0])
                preemptive_mask[k] = bool(decoder.last_preemptive_fallback[0])
        elif is_relay:
            primary_success[k] = bool(decoder.last_decode_success[0])
            iterations[k] = int(decoder.last_decode_iterations[0])
    total_seconds = time.perf_counter() - start

    if has_hybrid:
        decoder.last_primary_success = primary_success
        decoder.last_decode_iterations = iterations
        decoder.last_fallback = fallback_mask
        decoder.last_final_success = final_success
        if has_predictive:
            decoder.last_primary_attempted = primary_attempted
            decoder.last_preemptive_fallback = preemptive_mask
    elif is_relay:
        decoder.last_decode_success = primary_success
        decoder.last_decode_iterations = iterations

    p50, p95, p99 = np.percentile(latencies_ms, [50, 95, 99])
    perf = PerformanceResult(
        mode="offline_batch1",
        shots=shots,
        warmup_shots=warmup_shots,
        total_seconds=total_seconds,
        mean_latency_ms=float(latencies_ms.mean()),
        p50_latency_ms=float(p50),
        p95_latency_ms=float(p95),
        p99_latency_ms=float(p99),
        throughput_shots_per_second=shots / total_seconds,
    ).to_dict()
    return predictions, decoder_diagnostics(decoder), perf


def run_hardness_prediction_experiment(config: dict[str, Any]) -> dict[str, Any]:
    train_report = json.loads(Path(config["train_report"]).read_text())
    validation_report = json.loads(Path(config["validation_report"]).read_text())
    candidate_name = config.get("candidate_name", "alpha_0_90")
    l2 = float(config.get("l2", 0.01))
    model, model_metrics = train_hardness_model(
        train_report,
        validation_report,
        candidate_name,
        l2=l2,
    )
    max_fpr = config.get("conservative_max_fpr")
    conservative_model = None
    conservative_metrics = None
    if max_fpr is not None:
        train_X, train_y = report_features(train_report, candidate_name)
        val_X, val_y = report_features(validation_report, candidate_name)
        conservative_model = calibrate_threshold(
            model, val_X, val_y, max_false_positive_rate=float(max_fpr)
        )
        conservative_metrics = {
            "train": evaluate_hardness_model(conservative_model, train_X, train_y),
            "validation": evaluate_hardness_model(conservative_model, val_X, val_y),
        }

    circuit, reference = load_reference_circuit(config["reference_circuit"])
    seed = split_seeds(config["seed"])["test"]
    data = sample_syndromes(circuit, int(config["shots"]), seed)
    train_candidate = next(
        item for item in train_report["candidates"] if item["name"] == candidate_name
    )
    relay_options = train_candidate.get("relay_bp")
    if relay_options is None:
        config_candidate = next(
            item for item in train_report["config"]["candidates"] if item["name"] == candidate_name
        )
        relay_options = config_candidate["relay_bp"]

    def make_primary() -> Decoder:
        return _make_decoder(
            "relay_bp", circuit, {"seed": config["seed"], "relay_bp": relay_options}
        )

    def make_bplsd() -> BPLSDDecoder:
        return BPLSDDecoder.from_circuit(circuit, **config.get("bp_lsd", {}))

    decoders: dict[str, Decoder] = {
        "relay_bp": make_primary(),
        "relay_bp_fallback": FailureFallbackDecoder(make_primary(), make_bplsd()),
        "relay_bp_predictive": PredictiveFallbackDecoder(
            make_primary(), make_bplsd(), model, fallback_on_primary_failure=False
        ),
        "bp_lsd": make_bplsd(),
    }
    if conservative_model is not None:
        decoders["relay_bp_predictive_conservative"] = PredictiveFallbackDecoder(
            make_primary(),
            make_bplsd(),
            conservative_model,
            fallback_on_primary_failure=False,
        )
        decoders["relay_bp_predictive_hybrid"] = PredictiveFallbackDecoder(
            make_primary(),
            make_bplsd(),
            conservative_model,
            fallback_on_primary_failure=True,
        )

    latency_shots = int(config.get("latency_shots", 0))
    warmup_shots = int(config.get("latency_warmup", 1))
    rows: dict[str, Any] = {}
    predictions: dict[str, np.ndarray] = {}
    for name, decoder in decoders.items():
        t0 = time.perf_counter()
        if latency_shots == len(data.detection_events) and latency_shots > 0:
            predicted, diag, perf = _predict_and_time_all_shots(
                decoder, data.detection_events, warmup_shots=warmup_shots
            )
            row = logical_error_rate(
                predicted, data.observable_flips, config.get("confidence", 0.95)
            ).to_dict()
            row.update(diag)
            row["performance"] = perf
        else:
            predicted = decoder.predict(data.detection_events)
            row = logical_error_rate(
                predicted, data.observable_flips, config.get("confidence", 0.95)
            ).to_dict()
            row.update(decoder_diagnostics(decoder))
            if latency_shots > 0:
                row["performance"] = benchmark_decoder(
                    decoder,
                    data.detection_events,
                    shots=latency_shots,
                    warmup_shots=warmup_shots,
                ).to_dict()
        predictions[name] = predicted
        rows[name] = row
        print(
            f"[{name}] errors={row['num_errors']}/{row['shots']} "
            f"elapsed={time.perf_counter() - t0:.1f}s",
            file=sys.stderr,
            flush=True,
        )

    dem = circuit.detector_error_model()
    all_features = shot_hardness_features(dem, data.detection_events)
    feature_indices = [FEATURE_NAMES.index(name) for name in model.feature_names]
    test_X = all_features[:, feature_indices]
    failures = ~np.asarray(decoders["relay_bp"].last_decode_success, dtype=bool)
    model_metrics["test"] = evaluate_hardness_model(model, test_X, failures)
    result: dict[str, Any] = {
        "config": config,
        "reference": reference,
        "git_commit": git_commit_hash(),
        "seed": seed,
        "model": model.to_dict(),
        "model_metrics": model_metrics,
        "decoders": rows,
        "pairwise_comparisons": _pairwise_comparisons(predictions, data.observable_flips),
    }
    if conservative_model is not None and conservative_metrics is not None:
        conservative_metrics["test"] = evaluate_hardness_model(
            conservative_model, test_X, failures
        )
        result["conservative_model"] = conservative_model.to_dict()
        result["conservative_model_metrics"] = conservative_metrics
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run_hardness_prediction_experiment(load_config(args.config))
    for split, metrics in report["model_metrics"].items():
        print(
            f"{split}: AUC={metrics['roc_auc']} "
            f"balanced_accuracy={metrics['balanced_accuracy']} "
            f"fallback_rate={metrics['fallback_rate']}"
        )
    for name, row in report["decoders"].items():
        print(f"{name}: errors={row['num_errors']}/{row['shots']}")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "hardness_prediction.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
