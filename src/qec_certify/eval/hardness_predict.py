"""Train a hardness model and evaluate predictive fallback on a fresh independent seed.

Usage::

    python -m qec_certify.eval.hardness_predict \
        --config configs/qldpc_hardness_predict.yaml --out runs/qldpc_hardness_predict
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from qec_certify.codes import load_reference_circuit
from qec_certify.decoders import BPLSDDecoder, PredictiveFallbackDecoder
from qec_certify.eval.hardness import FEATURE_NAMES, shot_hardness_features
from qec_certify.eval.hardness_model import evaluate_hardness_model, train_hardness_model
from qec_certify.eval.metrics import benchmark_decoder, logical_error_rate
from qec_certify.eval.qldpc import _make_decoder, _pairwise_comparisons, decoder_diagnostics
from qec_certify.sim import sample_syndromes
from qec_certify.utils import git_commit_hash, load_config, split_seeds


def run_hardness_prediction_experiment(config: dict[str, Any]) -> dict[str, Any]:
    train_report = json.loads(Path(config["train_report"]).read_text())
    validation_report = json.loads(Path(config["validation_report"]).read_text())
    candidate_name = config.get("candidate_name", "alpha_0_90")
    model, model_metrics = train_hardness_model(
        train_report,
        validation_report,
        candidate_name,
        l2=float(config.get("l2", 0.01)),
    )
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

    primary = _make_decoder(
        "relay_bp", circuit, {"seed": config["seed"], "relay_bp": relay_options}
    )
    fallback = BPLSDDecoder.from_circuit(circuit, **config.get("bp_lsd", {}))
    predictive = PredictiveFallbackDecoder(primary, fallback, model)
    decoders = {
        "relay_bp": _make_decoder(
            "relay_bp", circuit, {"seed": config["seed"], "relay_bp": relay_options}
        ),
        "relay_bp_predictive": predictive,
        "bp_lsd": fallback,
    }
    rows = {}
    predictions = {}
    for name, decoder in decoders.items():
        predicted = decoder.predict(data.detection_events)
        predictions[name] = predicted
        row = logical_error_rate(
            predicted, data.observable_flips, config.get("confidence", 0.95)
        ).to_dict()
        row.update(decoder_diagnostics(decoder))
        if config.get("latency_shots", 0):
            row["performance"] = benchmark_decoder(
                decoder,
                data.detection_events,
                shots=int(config["latency_shots"]),
                warmup_shots=int(config.get("latency_warmup", 1)),
            ).to_dict()
        rows[name] = row

    dem = circuit.detector_error_model()
    all_features = shot_hardness_features(dem, data.detection_events)
    feature_indices = [FEATURE_NAMES.index(name) for name in model.feature_names]
    failures = ~np.asarray(decoders["relay_bp"].last_decode_success, dtype=bool)
    model_metrics["test"] = evaluate_hardness_model(
        model, all_features[:, feature_indices], failures
    )
    return {
        "config": config,
        "reference": reference,
        "git_commit": git_commit_hash(),
        "seed": seed,
        "model": model.to_dict(),
        "model_metrics": model_metrics,
        "decoders": rows,
        "pairwise_comparisons": _pairwise_comparisons(predictions, data.observable_flips),
    }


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
