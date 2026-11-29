"""Empirical syndrome-only DEM calibration and prior discrepancy metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import stim
from scipy.stats import spearmanr


def _aggregate_graphlike_probabilities(
    dem: stim.DetectorErrorModel,
) -> tuple[
    dict[tuple[int, ...], float],
    list[tuple[str, list[float], list[stim.DemTarget], list[tuple[int, ...]]]],
]:
    """Collect aggregated graphlike component probabilities and flattened DEM instructions."""
    probabilities: dict[tuple[int, ...], float] = {}
    parsed: list[tuple[str, list[float], list[stim.DemTarget], list[tuple[int, ...]]]] = []
    for inst in dem.flattened():
        if inst.type != "error":
            parsed.append((inst.type, inst.args_copy(), inst.targets_copy(), []))
            continue
        p = float(inst.args_copy()[0])
        components: list[tuple[int, ...]] = []
        current: list[stim.DemTarget] = []
        for target in [*inst.targets_copy(), None]:
            if target is not None and not target.is_separator():
                current.append(target)
                continue
            detectors = tuple(sorted(t.val for t in current if t.is_relative_detector_id()))
            if detectors:
                components.append(detectors)
                if len(detectors) <= 2:
                    prev = probabilities.get(detectors, 0.0)
                    probabilities[detectors] = prev * (1.0 - p) + p * (1.0 - prev)
            current = []
        parsed.append(("error", [p], inst.targets_copy(), components))
    return probabilities, parsed


def calibrate_dem_from_syndromes(
    template_dem: stim.DetectorErrorModel,
    detection_events: np.ndarray,
    *,
    prior_shots: float = 200.0,
    min_ratio: float = 0.05,
    max_ratio: float = 20.0,
) -> stim.DetectorErrorModel:
    """Calibrate DEM error probabilities using only unlabeled detector syndromes.

    Uses second-order parity-moment inversion (Spitz et al.) shrunk toward ``template_dem``
    priors with pseudocount ``prior_shots``. Each ``error(p)`` mechanism (including decomposed
    hyperedges) is scaled by the geometric mean of its component probability ratios, preserving
    ``^`` separators, logical observables, and detector coordinates.
    """
    dets = np.asarray(detection_events, dtype=bool)
    if dets.ndim != 2 or dets.shape[1] != template_dem.num_detectors:
        raise ValueError(
            f"detection_events must have shape (shots, {template_dem.num_detectors}), "
            f"got {dets.shape}"
        )
    if prior_shots < 0:
        raise ValueError(f"prior_shots must be non-negative, got {prior_shots}")
    if not (0.0 < min_ratio <= 1.0 <= max_ratio):
        raise ValueError("min_ratio and max_ratio must satisfy 0 < min_ratio <= 1 <= max_ratio")

    num_shots, num_detectors = dets.shape
    if num_shots == 0:
        return template_dem.copy()

    spins = 1.0 - 2.0 * dets.astype(np.float64)
    mean_spin = spins.mean(axis=0)
    corr_spin = (spins.T @ spins) / num_shots

    nominal_probs, parsed = _aggregate_graphlike_probabilities(template_dem)
    emp_weight = num_shots / (num_shots + prior_shots)
    component_ratios: dict[tuple[int, ...], float] = {}
    incident_spin_prod = np.ones(num_detectors, dtype=np.float64)

    for key, p0 in nominal_probs.items():
        if len(key) != 2:
            continue
        u, v = key
        denom = float(corr_spin[u, v])
        numer = float(mean_spin[u] * mean_spin[v])
        if denom > 1e-6 and numer > 0.0:
            s2 = float(np.clip(numer / denom, 1e-6, 1.0))
            p_hat = 0.5 * (1.0 - math.sqrt(s2))
        else:
            p_hat = p0
        p_est = float(np.clip(emp_weight * p_hat + (1.0 - emp_weight) * p0, 1e-7, 0.49))
        component_ratios[key] = p_est / max(p0, 1e-12)
        s_uv = 1.0 - 2.0 * p_est
        incident_spin_prod[u] *= s_uv
        incident_spin_prod[v] *= s_uv

    for key, p0 in nominal_probs.items():
        if len(key) != 1:
            continue
        (u,) = key
        if incident_spin_prod[u] > 1e-6 and mean_spin[u] > 0.0:
            s_b = float(np.clip(mean_spin[u] / incident_spin_prod[u], 1e-6, 1.0))
            p_hat = 0.5 * (1.0 - s_b)
        else:
            p_hat = p0
        p_est = float(np.clip(emp_weight * p_hat + (1.0 - emp_weight) * p0, 1e-7, 0.49))
        component_ratios[key] = p_est / max(p0, 1e-12)

    calibrated = stim.DetectorErrorModel()
    for kind, args, targets, components in parsed:
        if kind != "error":
            calibrated.append(kind, args, targets)
            continue
        p = args[0]
        ratios = [
            float(np.clip(component_ratios[comp], min_ratio, max_ratio))
            for comp in components
            if comp in component_ratios
        ]
        scale = float(np.exp(np.mean(np.log(ratios)))) if ratios else 1.0
        p_new = float(np.clip(p * scale, 1e-7, 0.49))
        calibrated.append("error", p_new, targets)
    return calibrated


def dem_edge_discrepancy(
    reference_dem: stim.DetectorErrorModel,
    candidate_dem: stim.DetectorErrorModel,
) -> dict[str, Any]:
    """Compare aggregated graphlike DEM edge probabilities and log-odds weights."""
    ref_probs, _ = _aggregate_graphlike_probabilities(reference_dem)
    cand_probs, _ = _aggregate_graphlike_probabilities(candidate_dem)
    shared = sorted(set(ref_probs) & set(cand_probs))
    if not shared:
        return {
            "num_edges": 0,
            "weight_mae": None,
            "probability_mae": None,
            "spearman_rho": None,
        }
    ref_p = np.clip([ref_probs[k] for k in shared], 1e-12, 1.0 - 1e-12)
    cand_p = np.clip([cand_probs[k] for k in shared], 1e-12, 1.0 - 1e-12)
    ref_w = np.log((1.0 - ref_p) / ref_p)
    cand_w = np.log((1.0 - cand_p) / cand_p)
    rho = None
    if len(shared) >= 2 and np.ptp(ref_w) > 0 and np.ptp(cand_w) > 0:
        stat = spearmanr(ref_w, cand_w).statistic
        if np.isfinite(stat):
            rho = float(stat)
    return {
        "num_edges": len(shared),
        "weight_mae": float(np.mean(np.abs(cand_w - ref_w))),
        "probability_mae": float(np.mean(np.abs(cand_p - ref_p))),
        "spearman_rho": rho,
    }
