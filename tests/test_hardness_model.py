import json

import numpy as np
import pytest
import stim

from qec_certify.decoders import BPLSDDecoder, PredictiveFallbackDecoder, RelayBPDecoder
from qec_certify.eval.hardness import run_hardness_experiment
from qec_certify.eval.hardness_model import (
    HardnessLogisticModel,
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


def test_predictive_fallback_routes_using_model():
    dem = stim.DetectorErrorModel("error(0.1) D0 D1 L0")
    primary = RelayBPDecoder(dem, pre_iter=5, num_sets=2, set_max_iter=5)
    model = HardnessLogisticModel(
        mean=np.zeros(3), scale=np.ones(3), coefficients=np.zeros(3), intercept=0, threshold=0.4
    )
    decoder = PredictiveFallbackDecoder(primary, BPLSDDecoder(dem, max_iter=5), model)
    predictions = decoder.predict(np.array([[0, 0], [1, 1]], dtype=bool))
    assert predictions.tolist() == [[False], [True]]
    assert decoder.last_fallback.all()
    assert decoder.last_final_success.all()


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
    result = run_hardness_prediction_experiment(
        {
            "train_report": str(train_path),
            "validation_report": str(validation_path),
            "candidate_name": "alpha_0_90",
            "reference_circuit": "bb18_d3_p003",
            "seed": 47,
            "shots": 10,
            "bp_lsd": {"max_iter": 5},
            "latency_shots": 0,
        }
    )
    assert result["model_metrics"]["test"]["shots"] == 10
    assert result["decoders"]["relay_bp_predictive"]["final_decode_failures"] == 0
    assert "bp_lsd__vs__relay_bp_predictive" in result["pairwise_comparisons"]
