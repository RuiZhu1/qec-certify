import json

import numpy as np
import pytest
import stim

from qec_certify.decoders import BPLSDDecoder, PredictiveFallbackDecoder, RelayBPDecoder
from qec_certify.eval.hardness import run_hardness_experiment
from qec_certify.eval.hardness_model import (
    HardnessLogisticModel,
    calibrate_threshold,
    evaluate_hardness_model,
    fit_hardness_model,
)
from qec_certify.eval.hardness_predict import run_hardness_prediction_experiment


def test_logistic_hardness_model_learns_failure_relation():
    rng = np.random.default_rng(0)
    train_features = rng.normal(size=(200, 3))
    train_failures = rng.random(200) < 1 / (1 + np.exp(-(2 * train_features[:, 0] - 1)))
    model = fit_hardness_model(train_features, train_failures)
    probabilities = model.predict_proba(train_features)
    assert probabilities.shape == (200,)
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    metrics = evaluate_hardness_model(model, train_features, train_failures)
    assert metrics["roc_auc"] > 0.7
    assert metrics["log_loss"] > 0


def test_hardness_model_requires_both_classes():
    with pytest.raises(ValueError, match="both successful and failed"):
        fit_hardness_model(np.zeros((3, 3)), np.zeros(3, dtype=bool))


def test_predictive_fallback_routes_using_model(monkeypatch):
    dem = stim.DetectorErrorModel("error(0.1) D0 D1 L0")
    primary = RelayBPDecoder(dem, pre_iter=5, num_sets=2, set_max_iter=5)

    def fail_if_called(_dets):
        raise AssertionError("primary.predict must not be called when all shots are routed")

    monkeypatch.setattr(primary, "predict", fail_if_called)
    model = HardnessLogisticModel(
        mean=np.zeros(3), scale=np.ones(3), coefficients=np.zeros(3), intercept=0, threshold=0.4
    )
    decoder = PredictiveFallbackDecoder(primary, BPLSDDecoder(dem, max_iter=5), model)
    predictions = decoder.predict(np.array([[0, 0], [1, 1]], dtype=bool))
    assert predictions.tolist() == [[False], [True]]
    assert decoder.last_fallback.all()
    assert not decoder.last_primary_attempted.any()
    assert (decoder.last_decode_iterations == 0).all()
    assert decoder.last_final_success.all()


def test_conservative_threshold_respects_fpr_budget():
    features = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]])
    failures = np.array([False, False, False, True])
    base = HardnessLogisticModel(
        mean=np.zeros(3),
        scale=np.ones(3),
        coefficients=np.array([1.0, 0.0, 0.0]),
        intercept=-1.5,
        threshold=0.5,
    )
    calibrated = calibrate_threshold(base, features, failures, max_false_positive_rate=0.0)
    assert calibrated.fpr_budget_met is True
    metrics = evaluate_hardness_model(calibrated, features, failures)
    assert metrics["false_positive_rate"] == 0.0
    assert metrics["failure_recall"] == 1.0


def test_hardness_training_and_independent_predictive_experiment(tmp_path):
    options = {
        "implementation": "f32",
        "alpha": 0.90,
        "gamma0": 0.125,
        "pre_iter": 5,
        "num_sets": 2,
        "set_max_iter": 5,
        "gamma_dist_interval": [-0.24, 0.66],
        "stop_nconv": 1,
    }

    def report(seed):
        return run_hardness_experiment(
            {
                "name": "test_hardness_model",
                "seed": seed,
                "reference_circuit": "bb18_d3_p003",
                "shots": 30,
                "candidates": [{"name": "alpha_0_90", "relay_bp": options}],
            }
        )

    train_path = tmp_path / "train.json"
    validation_path = tmp_path / "validation.json"
    train_path.write_text(json.dumps(report(41)))
    validation_path.write_text(json.dumps(report(43)))
    base_cfg = {
        "train_report": str(train_path),
        "validation_report": str(validation_path),
        "candidate_name": "alpha_0_90",
        "conservative_max_fpr": 0.05,
        "reference_circuit": "bb18_d3_p003",
        "seed": 47,
        "shots": 10,
        "bp_lsd": {"max_iter": 5},
        "latency_shots": 0,
    }
    result = run_hardness_prediction_experiment(base_cfg)
    assert result["model_metrics"]["test"]["shots"] == 10
    pred_row = result["decoders"]["relay_bp_predictive"]
    assert pred_row["final_decode_failures"] == pred_row["primary_decode_failures_attempted"]
    assert result["decoders"]["relay_bp_predictive_hybrid"]["final_decode_failures"] == 0
    assert "bp_lsd__vs__relay_bp_predictive" in result["pairwise_comparisons"]

    timed = run_hardness_prediction_experiment(
        {**base_cfg, "latency_shots": 10, "latency_warmup": 1}
    )
    for name in result["decoders"]:
        for key in (
            "num_errors",
            "decode_failures",
            "fallback_calls",
            "final_decode_failures",
        ):
            if key in result["decoders"][name]:
                assert timed["decoders"][name][key] == result["decoders"][name][key]
        assert timed["decoders"][name]["performance"]["shots"] == 10
