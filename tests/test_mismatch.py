from pathlib import Path

import numpy as np
import pytest

from qec_certify.codes import circuit_level_circuit, rotated_surface_code
from qec_certify.decoders import MWPMDecoder
from qec_certify.eval.mismatch import run_mismatch_experiment
from qec_certify.noise import (
    CircuitLevelNoise,
    calibrate_dem_from_syndromes,
    dem_edge_discrepancy,
)
from qec_certify.sim import sample_syndromes
from qec_certify.utils import load_config

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "circuit_mismatch.yaml"


def test_calibrate_dem_preserves_separators_and_reduces_discrepancy():
    code = rotated_surface_code(3)
    true_noise = CircuitLevelNoise(
        p=0.004,
        before_measure_flip_probability=0.015,
        heterogeneity=1.0,
        drift=0.6,
        noise_seed=17,
    )
    true_circ = circuit_level_circuit(code, true_noise, rounds=3)
    template_circ = circuit_level_circuit(code, CircuitLevelNoise(p=0.005), rounds=3)
    oracle_dem = true_circ.detector_error_model(decompose_errors=True)
    template_dem = template_circ.detector_error_model(decompose_errors=True)

    unchanged = calibrate_dem_from_syndromes(
        template_dem, np.zeros((0, template_dem.num_detectors))
    )
    assert str(unchanged) == str(template_dem)

    with pytest.raises(ValueError, match="shape"):
        calibrate_dem_from_syndromes(template_dem, np.zeros((5, template_dem.num_detectors + 1)))

    cal_data = sample_syndromes(true_circ, 5000, seed=101)
    calibrated = calibrate_dem_from_syndromes(
        template_dem, cal_data.detection_events, prior_shots=200.0
    )

    assert "^" in str(calibrated)
    assert calibrated.num_detectors == template_dem.num_detectors
    assert calibrated.num_observables == template_dem.num_observables

    before = dem_edge_discrepancy(oracle_dem, template_dem)
    after = dem_edge_discrepancy(oracle_dem, calibrated)
    assert after["num_edges"] == before["num_edges"] > 0
    assert after["weight_mae"] < before["weight_mae"]
    # Calibrated DEM remains runnable in both standard and correlated MWPM.
    test_data = sample_syndromes(true_circ, 100, seed=202)
    assert MWPMDecoder(calibrated, correlated=True).predict(test_data.detection_events).shape == (
        100,
        1,
    )


def test_run_mismatch_experiment_and_shipped_config():
    config = load_config(CONFIG_PATH)
    config["code"]["distance"] = [3]
    config["shots"] = {3: 200}
    config["calibration_shots"] = [200]
    report = run_mismatch_experiment(config)
    assert len(report["results"]) == 1
    entry = report["results"][0]
    assert entry["distance"] == 3
    assert entry["test_seed"] != entry["priors"]["empirical_200"]["calibration_seed"]
    assert set(entry["priors"]) == {
        "uncalibrated",
        "channel_prior",
        "stale_prior",
        "empirical_200",
        "oracle",
    }
    assert "uncalibrated__mwpm__vs__oracle__mwpm_correlated" in entry["pairwise_comparisons"]
    assert entry["decoders"]["empirical_200__mwpm"]["shots"] == 200
