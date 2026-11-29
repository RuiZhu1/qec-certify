import numpy as np
import pytest
import stim

from qec_certify.eval.hardness import (
    FEATURE_NAMES,
    analyze_hardness,
    detector_graph,
    run_hardness_experiment,
    shot_hardness_features,
)


def test_detector_graph_and_shot_features():
    dem = stim.DetectorErrorModel("error(0.1) D0 D1\nerror(0.1) D1 D2\nerror(0.1) D0 D1 D2 L0")
    graph = detector_graph(dem)
    assert graph.nnz == 6
    events = np.array([[1, 1, 1], [1, 0, 1], [0, 0, 0]], dtype=bool)
    features = shot_hardness_features(dem, events)
    assert features.shape == (3, len(FEATURE_NAMES))
    np.testing.assert_allclose(features[0, :6], [3, 1, 0, 3, 3, 2])
    np.testing.assert_allclose(features[1, :6], [2, 1, 0, 2, 1, 1])
    assert not features[2, :6].any()
    assert np.isnan(features[:2, 6:]).all()


def test_hardness_feature_effects():
    features = np.zeros((2, len(FEATURE_NAMES)))
    features[:, 0] = [1, 3]
    features[:, 6] = np.nan
    analysis = analyze_hardness(features, np.array([True, False]), np.array([1, 10]))
    assert analysis["successes"] == 1
    assert analysis["failures"] == 1
    effect = analysis["feature_effects"]["syndrome_weight"]
    assert effect["success_mean"] == 1
    assert effect["failure_mean"] == 3
    assert effect["spearman_iterations"] == pytest.approx(1)
    assert effect["point_biserial_success"] == pytest.approx(-1)
    assert analysis["feature_effects"]["temporal_span"]["spearman_iterations"] is None


def test_hardness_experiment_retains_per_shot_diagnostics():
    candidate = {
        "implementation": "f32",
        "gamma0": 0.125,
        "pre_iter": 5,
        "num_sets": 2,
        "set_max_iter": 5,
        "gamma_dist_interval": [-0.24, 0.66],
        "stop_nconv": 1,
    }
    report = run_hardness_experiment(
        {
            "name": "test_hardness",
            "seed": 41,
            "reference_circuit": "bb18_d3_p003",
            "shots": 10,
            "candidates": [
                {"name": "first", "relay_bp": candidate},
                {"name": "second", "relay_bp": candidate},
            ],
        }
    )
    assert len(report["feature_values"]) == 10
    assert len(report["feature_values"][0]) == len(FEATURE_NAMES)
    assert [candidate["name"] for candidate in report["candidates"]] == ["first", "second"]
    for candidate in report["candidates"]:
        assert len(candidate["per_shot"]["success"]) == 10
        assert len(candidate["per_shot"]["iterations"]) == 10
        assert candidate["analysis"]["shots"] == 10
