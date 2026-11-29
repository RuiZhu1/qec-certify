import json
from pathlib import Path

import numpy as np
import pytest

from qec_certify.codes import code_capacity_circuit, rotated_surface_code
from qec_certify.decoders import MWPMDecoder, ResidualMLPConfig, ResidualMLPDecoder
from qec_certify.eval.hybrid import run_hybrid_experiment
from qec_certify.eval.report import generate_summary_report
from qec_certify.eval.report import main as report_main
from qec_certify.sim import sample_syndromes
from qec_certify.utils import load_config

HYBRID_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "hybrid_decoder.yaml"


def test_residual_mlp_unfitted_matches_base_and_fits_deterministically():
    circuit = code_capacity_circuit(rotated_surface_code(3), 0.08)
    mwpm = MWPMDecoder.from_circuit(circuit)
    train = sample_syndromes(circuit, 120, seed=11)
    val = sample_syndromes(circuit, 60, seed=12)
    test = sample_syndromes(circuit, 50, seed=13)

    cfg = ResidualMLPConfig(hidden_sizes=(16, 16), epochs=3, batch_size=32, seed=5)
    unfitted = ResidualMLPDecoder(mwpm, cfg)
    assert unfitted.parameter_count > 0
    np.testing.assert_array_equal(
        unfitted.predict(test.detection_events), mwpm.predict(test.detection_events)
    )
    assert unfitted.last_override_rate == 0.0

    first = ResidualMLPDecoder(mwpm, cfg).fit(train, val)
    second = ResidualMLPDecoder(mwpm, cfg).fit(train, val)
    assert first.history[0]["epoch"] == 0
    np.testing.assert_array_equal(
        first.predict(test.detection_events), second.predict(test.detection_events)
    )

    with pytest.raises(ValueError, match="requires training data"):
        ResidualMLPDecoder(mwpm, cfg).fit()


def test_run_hybrid_experiment_smoke():
    cfg = load_config(HYBRID_CONFIG)
    for key in ("correlated_code_capacity", "circuit_level_mismatch"):
        panel = cfg[key]
        panel["distances"] = [3]
        panel["train_shots"] = 100
        panel["val_shots"] = 50
        panel["test_shots"] = 100
        panel["repeats"] = 1
        panel["latency_shots"] = 5
        panel["mlp"]["epochs"] = 2
        panel["residual_mlp"]["epochs"] = 2
    report = run_hybrid_experiment(cfg)
    assert set(report["panels"]) == {"correlated_code_capacity", "circuit_level_mismatch"}
    corr_entry = report["panels"]["correlated_code_capacity"][0]
    assert "lower_bound" in corr_entry
    assert "residual_mlp" in corr_entry["learned"]
    mis_entry = report["panels"]["circuit_level_mismatch"][0]
    assert "governance_summary" in mis_entry
    assert mis_entry["learned"]["residual_on_calibrated"]["mean_latency_ms"]["mean"] > 0


def test_generate_summary_report_and_cli(tmp_path):
    runs_dir = tmp_path / "runs"
    (runs_dir / "bounds_benchmark").mkdir(parents=True)
    (runs_dir / "bounds_benchmark" / "bounds.json").write_text(
        json.dumps(
            {
                "git_commit": "abc123",
                "panels": {
                    "repetition_crossover": [
                        {
                            "code": {"family": "repetition", "distance": 3},
                            "noise": {"p": 0.1},
                            "lower_bound": {"value": 0.0127, "tightest_source": "coset_packing"},
                            "exact_ml_reference": {"ler": 0.0127},
                            "optimality_gaps": {"analytic_lower_over_exact_ml": 1.0},
                        }
                    ]
                },
            }
        )
    )
    (runs_dir / "qldpc_robustness_fresh").mkdir(parents=True)
    (runs_dir / "qldpc_robustness_fresh" / "sweep.json").write_text(
        json.dumps(
            {
                "cells": [
                    {
                        "experiment_seed": 20261124,
                        "report": {
                            "git_commit": "def456",
                            "reference": {"p": 0.005},
                            "paired_comparison": None,
                            "pairwise_comparisons": {
                                "bp_lsd__vs__relay_bp": {"mcnemar_pvalue": 1e-6}
                            },
                            "decoders": {
                                "bp_lsd": {"num_errors": 99, "shots": 200},
                                "relay_bp": {
                                    "num_errors": 37,
                                    "shots": 200,
                                    "performance": {"mean_latency_ms": 2140.0},
                                },
                            },
                        },
                    }
                ]
            }
        )
    )
    out_md = runs_dir / "summary_report.md"
    report_main(["--runs-dir", str(runs_dir), "--out", str(out_md)])
    md_text = out_md.read_text()
    manifest = json.loads((runs_dir / "summary_manifest.json").read_text())
    assert set(manifest["sections_present"]) == {"bounds_benchmark", "qldpc_robustness"}
    assert "repetition_d3" in md_text
    assert "99/200" in md_text
    assert generate_summary_report(runs_dir)[0] == md_text
