"""Per-shot detector-graph hardness features and Relay-BP convergence analysis.

Usage::

    python -m qec_certify.eval.hardness --config configs/qldpc_hardness.yaml \
        --out runs/qldpc_hardness
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import stim
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import pointbiserialr, spearmanr

from qec_certify.codes import load_reference_circuit
from qec_certify.eval.metrics import logical_error_rate
from qec_certify.sim import sample_syndromes
from qec_certify.utils import git_commit_hash, load_config, split_seeds

FEATURE_NAMES = (
    "syndrome_weight",
    "connected_components",
    "isolated_detectors",
    "largest_component",
    "active_edges",
    "mean_degree",
    "temporal_span",
    "spatial_span",
)


def detector_graph(dem: stim.DetectorErrorModel) -> csr_matrix:
    """Undirected graph joining detectors touched by the same DEM error mechanism."""
    edges = set()
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        detectors = sorted(
            {target.val for target in inst.targets_copy() if target.is_relative_detector_id()}
        )
        edges.update(combinations(detectors, 2))
    if not edges:
        return csr_matrix((dem.num_detectors, dem.num_detectors), dtype=np.uint8)
    rows, cols = zip(*sorted(edges), strict=True)
    rows = np.asarray(rows)
    cols = np.asarray(cols)
    return csr_matrix(
        (
            np.ones(2 * len(edges), dtype=np.uint8),
            (np.concatenate([rows, cols]), np.concatenate([cols, rows])),
        ),
        shape=(dem.num_detectors, dem.num_detectors),
    )


def shot_hardness_features(
    dem: stim.DetectorErrorModel, detection_events: np.ndarray
) -> np.ndarray:
    """Compute structural features of the active detector subgraph for every shot."""
    events = np.asarray(detection_events, dtype=bool)
    if events.ndim != 2 or events.shape[1] != dem.num_detectors:
        raise ValueError(
            f"expected detection events of shape (shots, {dem.num_detectors}), got {events.shape}"
        )
    graph = detector_graph(dem).tocsr()
    coordinates = dem.get_detector_coordinates()
    features = np.zeros((len(events), len(FEATURE_NAMES)), dtype=np.float64)
    for shot, det in enumerate(events):
        active = np.flatnonzero(det)
        weight = len(active)
        features[shot, 0] = weight
        if not weight:
            continue
        subgraph = graph[active][:, active]
        component_count, labels = connected_components(subgraph, directed=False)
        degrees = np.asarray(subgraph.sum(axis=1)).ravel()
        edges = subgraph.nnz // 2
        features[shot, 1] = component_count
        features[shot, 2] = int((degrees == 0).sum())
        features[shot, 3] = int(np.bincount(labels).max())
        features[shot, 4] = edges
        features[shot, 5] = 2 * edges / weight
        active_coordinates = [coordinates[d] for d in active if coordinates.get(d)]
        features[shot, 6:] = np.nan
        if active_coordinates and len(active_coordinates[0]) >= 3:
            coords = np.asarray(active_coordinates)
            features[shot, 6] = float(np.ptp(coords[:, -1]))
            features[shot, 7] = float(np.ptp(coords[:, :-1], axis=0).max(initial=0))
    return features


def _correlation(method, values: np.ndarray, target: np.ndarray) -> float | None:
    if len(np.unique(values)) < 2 or len(np.unique(target)) < 2:
        return None
    return float(method(values, target).statistic)


def analyze_hardness(
    features: np.ndarray, success: np.ndarray, iterations: np.ndarray
) -> dict[str, Any]:
    """Relate per-shot graph features to Relay success and iteration count."""
    success = np.asarray(success, dtype=bool)
    iterations = np.asarray(iterations, dtype=np.float64)
    if len(features) != len(success) or len(success) != len(iterations):
        raise ValueError("features, success and iterations must have the same shot count")
    effects = {}
    for index, name in enumerate(FEATURE_NAMES):
        values = features[:, index]
        valid = np.isfinite(values)
        valid_values = values[valid]
        valid_success = success[valid]
        valid_iterations = iterations[valid]
        effects[name] = {
            "success_mean": (
                float(values[success & valid].mean()) if (success & valid).any() else None
            ),
            "failure_mean": (
                float(values[~success & valid].mean()) if (~success & valid).any() else None
            ),
            "spearman_iterations": _correlation(spearmanr, valid_values, valid_iterations),
            "point_biserial_success": _correlation(
                pointbiserialr, valid_values, valid_success.astype(np.int64)
            ),
        }
    return {
        "shots": len(success),
        "successes": int(success.sum()),
        "failures": int((~success).sum()),
        "mean_iterations": float(iterations.mean()),
        "p99_iterations": float(np.percentile(iterations, 99)),
        "max_iterations": int(iterations.max()),
        "feature_effects": effects,
    }


def run_hardness_experiment(config: dict[str, Any]) -> dict[str, Any]:
    """Run all candidates on identical shots and retain per-shot raw diagnostics."""
    circuit, reference = load_reference_circuit(config["reference_circuit"])
    dem = circuit.detector_error_model()
    seed = split_seeds(config["seed"])["test"]
    data = sample_syndromes(circuit, int(config["shots"]), seed)
    features = shot_hardness_features(dem, data.detection_events)
    from qec_certify.eval.qldpc import _make_decoder

    candidates = []
    for candidate in config["candidates"]:
        decoder = _make_decoder(
            "relay_bp",
            circuit,
            {"seed": config["seed"], "relay_bp": candidate["relay_bp"]},
        )
        predicted = decoder.predict(data.detection_events)
        errors = np.any(predicted != data.observable_flips, axis=1)
        success = decoder.last_decode_success.copy()
        iterations = decoder.last_decode_iterations.copy()
        candidates.append(
            {
                "name": candidate["name"],
                "relay_bp": candidate["relay_bp"],
                "ler": logical_error_rate(
                    predicted, data.observable_flips, config.get("confidence", 0.95)
                ).to_dict(),
                "analysis": analyze_hardness(features, success, iterations),
                "per_shot": {
                    "success": success.tolist(),
                    "iterations": iterations.tolist(),
                    "logical_errors": errors.tolist(),
                },
            }
        )
    return {
        "config": config,
        "reference": reference,
        "git_commit": git_commit_hash(),
        "seed": seed,
        "feature_names": FEATURE_NAMES,
        "feature_values": features.tolist(),
        "candidates": candidates,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run_hardness_experiment(load_config(args.config))
    for candidate in report["candidates"]:
        analysis = candidate["analysis"]
        print(
            f"{candidate['name']}: "
            f"errors={candidate['ler']['num_errors']}/{candidate['ler']['shots']} "
            f"success={analysis['successes']}/{analysis['shots']} "
            f"mean_iterations={analysis['mean_iterations']:.2f}"
        )
        ranked = sorted(
            analysis["feature_effects"].items(),
            key=lambda item: abs(item[1]["spearman_iterations"] or 0.0),
            reverse=True,
        )
        for name, effect in ranked[:3]:
            print(f"  {name}: Spearman(iterations)={effect['spearman_iterations']}")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "hardness.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
