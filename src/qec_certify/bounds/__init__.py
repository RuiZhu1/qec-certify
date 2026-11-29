"""Information-theoretic and analytic bounds on logical error rate (M5)."""

from qec_certify.bounds.certificate import analytic_lower_bound, build_certificate
from qec_certify.bounds.entropic import (
    FanoBoundResult,
    binary_entropy_bits,
    code_capacity_hashing_reference,
    dem_fano_lower_bound,
    invert_fano_lower_bound,
)
from qec_certify.bounds.packing import (
    PackingBoundResult,
    block_involution_error,
    coset_packing_lower_bound,
    merged_mechanisms,
)

__all__ = [
    "FanoBoundResult",
    "PackingBoundResult",
    "analytic_lower_bound",
    "binary_entropy_bits",
    "block_involution_error",
    "build_certificate",
    "code_capacity_hashing_reference",
    "coset_packing_lower_bound",
    "dem_fano_lower_bound",
    "invert_fano_lower_bound",
    "merged_mechanisms",
]
