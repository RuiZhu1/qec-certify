from pathlib import Path

import numpy as np
import pytest
import stim

from qec_certify.bounds import (
    analytic_lower_bound,
    block_involution_error,
    build_certificate,
    code_capacity_hashing_reference,
    coset_packing_lower_bound,
    dem_fano_lower_bound,
)
from qec_certify.codes import (
    circuit_level_circuit,
    code_capacity_circuit,
    load_reference_circuit,
    repetition_code,
    rotated_surface_code,
)
from qec_certify.decoders import ExactMLDecoder
from qec_certify.eval.bounds import run_bounds_benchmark
from qec_certify.noise import BiasedPauli, CorrelatedPairs
from qec_certify.utils import load_config

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "bounds_benchmark.yaml"


@pytest.mark.parametrize("distance", [3, 5, 7])
@pytest.mark.parametrize("p", [0.01, 0.10, 0.35, 0.48])
def test_analytic_bound_valid_on_repetition_codes(distance, p):
    dem = code_capacity_circuit(repetition_code(distance), p).detector_error_model()
    exact_ml = ExactMLDecoder(dem).optimal_logical_error_rate
    bound = analytic_lower_bound(dem)
    assert bound["value"] <= exact_ml + 1e-12
    assert bound["coset_packing"]["lower_bound"] == pytest.approx(exact_ml, rel=1e-9, abs=1e-12)
    assert bound["dem_fano"]["lower_bound"] <= exact_ml + 1e-12


def test_dem_fano_captures_high_noise_repetition_regime():
    dem = code_capacity_circuit(repetition_code(5), 0.48).detector_error_model()
    exact_ml = ExactMLDecoder(dem).optimal_logical_error_rate
    fano = dem_fano_lower_bound(dem)
    assert fano.lower_bound > 0.10
    assert fano.lower_bound <= exact_ml + 1e-12


@pytest.mark.parametrize("basis", ["X", "Z"])
@pytest.mark.parametrize(
    "noise",
    [0.01, 0.05, BiasedPauli(p=0.05, bias=10.0), CorrelatedPairs(p=0.05, correlation=0.5)],
)
def test_analytic_bound_valid_on_d3_surface_codes(basis, noise):
    dem = code_capacity_circuit(rotated_surface_code(3), noise, basis=basis).detector_error_model()
    exact_ml = ExactMLDecoder(dem).optimal_logical_error_rate
    bound = analytic_lower_bound(dem)
    assert 0.0 < bound["value"] <= exact_ml + 1e-12


def test_analytic_bound_valid_on_random_synthetic_dems():
    rng = np.random.default_rng(20261130)
    for _ in range(10):
        dem = stim.DetectorErrorModel()
        num_det = 6
        num_obs = 2
        for _ in range(18):
            p = float(rng.choice([0.05, 0.15, 0.4, 0.7]))
            det_mask = int(rng.integers(0, 1 << num_det))
            obs_mask = int(rng.integers(0, 1 << num_obs))
            if det_mask == 0 and obs_mask == 0:
                continue
            targets = [
                stim.target_relative_detector_id(j) for j in range(num_det) if (det_mask >> j) & 1
            ]
            targets += [
                stim.target_logical_observable_id(b) for b in range(num_obs) if (obs_mask >> b) & 1
            ]
            dem.append("error", p, targets)
        exact_ml = ExactMLDecoder(dem).optimal_logical_error_rate
        bound = analytic_lower_bound(dem)
        assert bound["value"] <= exact_ml + 1e-12


def test_block_involution_dp_is_strictly_conservative():
    rng = np.random.default_rng(7)
    probs = rng.uniform(0.05, 0.35, size=12)
    exact_val, is_exact = block_involution_error(probs, exact_max_len=20)
    dp_val, dp_exact = block_involution_error(probs, exact_max_len=10)
    assert is_exact is True
    assert dp_exact is False
    assert dp_val <= exact_val + 1e-15
    assert dp_val >= 0.98 * exact_val


def test_coset_packing_recovers_exact_distances():
    for d in (3, 5):
        dem = circuit_level_circuit(rotated_surface_code(d), 0.005, rounds=d).detector_error_model()
        res = coset_packing_lower_bound(dem)
        assert res.min_block_weight == d
        assert res.lower_bound > 0.0

    circ_bb18, _ = load_reference_circuit("bb18_d3_p003")
    res_bb18 = coset_packing_lower_bound(circ_bb18.detector_error_model(), max_blocks=64)
    assert res_bb18.min_block_weight == 4
    assert res_bb18.lower_bound > 0.0


def test_certificate_hashing_and_bounds_benchmark_smoke():
    code = rotated_surface_code(3)
    dem = code_capacity_circuit(code, 0.05).detector_error_model()
    ml = ExactMLDecoder(dem).optimal_logical_error_rate
    cert = build_certificate(
        dem=dem,
        code_info={"family": "rotated_surface", "distance": 3},
        noise_info={"model": "depolarizing", "p": 0.05},
        decoder_name="ml_exact",
        achieved_ler=ml,
        achieved_kind="exact",
        exact_ml_ler=ml,
    )
    assert cert["optimality_gaps"]["achieved_over_exact_ml"] == pytest.approx(1.0)
    href = code_capacity_hashing_reference(code, 0.05)
    assert href["iid_exact"] is True
    assert href["iid_hashing_rate"] > href["code_rate"]

    cfg = load_config(CONFIG_PATH)
    cfg["repetition_crossover"] = {"distances": [3], "p": [0.02, 0.45]}
    cfg["surface_code_capacity"] = {
        "distances": [3],
        "p": [0.05],
        "structured": [],
    }
    cfg["surface_circuit_level"] = {"distances": [3], "p": 0.005, "shots": 100}
    cfg["qldpc_reference"] = {
        "circuits": [
            {
                "reference_circuit": "bb18_d3_p003",
                "shots": 20,
                "max_blocks": 16,
                "bp_lsd": {"max_iter": 10},
                "relay_bp": {
                    "implementation": "f32",
                    "alpha": 0.90,
                    "pre_iter": 5,
                    "num_sets": 2,
                    "set_max_iter": 5,
                },
            }
        ]
    }
    report = run_bounds_benchmark(cfg)
    assert set(report["panels"]) == {
        "repetition_crossover",
        "surface_code_capacity",
        "surface_circuit_level",
        "qldpc_reference",
    }
