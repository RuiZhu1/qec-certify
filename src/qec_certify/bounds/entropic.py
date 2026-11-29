"""Information-theoretic Fano DEM bounds and code-capacity hashing references."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import stim

from qec_certify.bounds.packing import merged_mechanisms
from qec_certify.codes.base import StabilizerCode
from qec_certify.noise import NoiseModel, as_noise_model, describe


def binary_entropy_bits(p: float) -> float:
    """Binary Shannon entropy ``h_2(p)`` in bits."""
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)


def invert_fano_lower_bound(conditional_entropy_bits: float, num_observables: int) -> float:
    """Invert Fano's inequality ``h_2(p_e) + p_e * log2(2^L - 1) >= H(L | S)`` conservatively."""
    if num_observables < 1 or conditional_entropy_bits <= 0.0:
        return 0.0
    max_error = 1.0 - 2.0 ** (-num_observables)
    if conditional_entropy_bits >= float(num_observables):
        return max_error
    log_alphabet_minus_one = math.log2((1 << num_observables) - 1)

    def fano_rhs(pe: float) -> float:
        return binary_entropy_bits(pe) + pe * log_alphabet_minus_one

    lo, hi = 0.0, max_error
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if fano_rhs(mid) < conditional_entropy_bits:
            lo = mid
        else:
            hi = mid
    return lo


@dataclass(frozen=True)
class FanoBoundResult:
    """Result of the DEM syndrome-nullity Fano lower bound."""

    lower_bound: float
    mechanism_entropy_bits: float
    detector_bits: int
    nullity_bits: int
    conditional_logical_entropy_lower_bits: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "lower_bound": self.lower_bound,
            "mechanism_entropy_bits": self.mechanism_entropy_bits,
            "detector_bits": self.detector_bits,
            "nullity_bits": self.nullity_bits,
            "conditional_logical_entropy_lower_bits": self.conditional_logical_entropy_lower_bits,
        }


def dem_fano_lower_bound(dem: stim.DetectorErrorModel) -> FanoBoundResult:
    """Analytic lower bound on optimal DEM LER via syndrome-nullity entropy accounting + Fano.

    With ``M'`` merged independent mechanisms forming the GF(2) symptom map
    ``E -> (S, L)`` of rank ``r`` and kernel dimension ``nullity = M' - r``:

        H(E) = H(S) + H(L | S) + H(E | S, L) <= D + H(L | S) + nullity

    so ``H(L | S) >= max(0, H(E) - D - nullity)``, which yields a lower bound on
    ``LER_ML(DEM)`` via Fano's inequality.
    """
    items = merged_mechanisms(dem)
    num_det = dem.num_detectors
    num_obs = dem.num_observables
    if not items or num_obs == 0:
        return FanoBoundResult(0.0, 0.0, num_det, 0, 0.0)

    mech_entropy = sum(binary_entropy_bits(prob) for _, _, prob in items)
    pivots: dict[int, int] = {}
    rank = 0
    for dets, obs_mask, _ in items:
        vec = obs_mask << num_det
        for d in dets:
            vec |= 1 << d
        while vec:
            lead = (vec & -vec).bit_length() - 1
            if lead in pivots:
                vec ^= pivots[lead]
            else:
                pivots[lead] = vec
                rank += 1
                break
    nullity = len(items) - rank
    cond_h_lower = min(float(num_obs), max(0.0, mech_entropy - float(num_det) - float(nullity)))
    lb = invert_fano_lower_bound(cond_h_lower, num_obs)
    return FanoBoundResult(
        lower_bound=float(lb),
        mechanism_entropy_bits=float(mech_entropy),
        detector_bits=num_det,
        nullity_bits=nullity,
        conditional_logical_entropy_lower_bits=float(cond_h_lower),
    )


def code_capacity_hashing_reference(
    code: StabilizerCode, noise: float | NoiseModel
) -> dict[str, Any]:
    """Asymptotic i.i.d. hashing-bound capacity reference for code-capacity Pauli channels."""
    desc = describe(as_noise_model(noise), code)
    code_rate = 1.0 / float(code.num_data_qubits)
    iid_hashing_rate = 1.0 - float(desc["entropy_bits"])
    return {
        "kind": "asymptotic_capacity_reference",
        "code_rate": code_rate,
        "single_qubit_entropy_bits": float(desc["entropy_bits"]),
        "iid_hashing_rate": iid_hashing_rate,
        "rate_margin": iid_hashing_rate - code_rate,
        "iid_exact": float(desc["neighbour_mutual_information_bits"]) == 0.0,
    }
