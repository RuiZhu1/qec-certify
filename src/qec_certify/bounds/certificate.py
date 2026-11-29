"""Unified analytic lower bounds and structured optimality certificate manifests."""

from __future__ import annotations

from typing import Any

import stim

from qec_certify.bounds.entropic import dem_fano_lower_bound
from qec_certify.bounds.packing import coset_packing_lower_bound


def analytic_lower_bound(
    dem: stim.DetectorErrorModel,
    *,
    max_blocks: int = 96,
) -> dict[str, Any]:
    """Combine coset-packing and DEM Fano bounds, returning the tighter valid lower bound."""
    packing = coset_packing_lower_bound(dem, max_blocks=max_blocks)
    fano = dem_fano_lower_bound(dem)
    if packing.lower_bound >= fano.lower_bound:
        value = packing.lower_bound
        tightest = "coset_packing"
    else:
        value = fano.lower_bound
        tightest = "dem_fano"
    return {
        "value": float(value),
        "kind": "analytic_lower_bound",
        "tightest_source": tightest,
        "coset_packing": packing.to_dict(),
        "dem_fano": fano.to_dict(),
    }


def build_certificate(
    *,
    dem: stim.DetectorErrorModel,
    code_info: dict[str, Any],
    noise_info: dict[str, Any],
    decoder_name: str | None = None,
    achieved_ler: float | None = None,
    achieved_kind: str | None = None,
    achieved_ci: tuple[float, float] | None = None,
    exact_ml_ler: float | None = None,
    exact_ml_kind: str | None = None,
    max_blocks: int = 96,
) -> dict[str, Any]:
    """Build a self-describing optimality certificate manifest for a DEM and optional decoder."""
    lb = analytic_lower_bound(dem, max_blocks=max_blocks)
    lb_val = float(lb["value"])
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "code": dict(code_info),
        "noise": dict(noise_info),
        "dem_summary": {
            "num_detectors": dem.num_detectors,
            "num_observables": dem.num_observables,
        },
        "assumptions": ["dem_independent_mechanisms", "faithful_noise_model"],
        "lower_bound": lb,
    }
    if exact_ml_ler is not None:
        manifest["exact_ml_reference"] = {
            "ler": float(exact_ml_ler),
            "kind": exact_ml_kind or "exact",
        }
    if achieved_ler is not None:
        achieved_entry: dict[str, Any] = {
            "decoder": decoder_name,
            "ler": float(achieved_ler),
            "kind": achieved_kind or "sampled",
        }
        if achieved_ci is not None:
            achieved_entry["ci_low"] = float(achieved_ci[0])
            achieved_entry["ci_high"] = float(achieved_ci[1])
        manifest["achieved"] = achieved_entry

        gaps: dict[str, float | None] = {
            "achieved_minus_analytic_lower": float(achieved_ler) - lb_val,
            "achieved_over_analytic_lower": (float(achieved_ler) / lb_val if lb_val > 0 else None),
        }
        if exact_ml_ler is not None:
            gaps["achieved_over_exact_ml"] = (
                float(achieved_ler) / float(exact_ml_ler) if exact_ml_ler > 0 else None
            )
            gaps["analytic_lower_over_exact_ml"] = (
                lb_val / float(exact_ml_ler) if exact_ml_ler > 0 else None
            )
        manifest["optimality_gaps"] = gaps
    elif exact_ml_ler is not None:
        manifest["optimality_gaps"] = {
            "analytic_lower_over_exact_ml": (
                lb_val / float(exact_ml_ler) if exact_ml_ler > 0 else None
            )
        }
    return manifest
