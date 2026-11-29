"""Measure-theoretic disjoint coset-packing lower bounds on DEM optimal LER."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import stim
from scipy.stats import binom


def merged_mechanisms(dem: stim.DetectorErrorModel) -> list[tuple[tuple[int, ...], int, float]]:
    """Aggregate independent DEM error mechanisms sharing identical ``(detectors, observables)``.

    Decomposition separators (``^``) are ignored because a mechanism flips the XOR of all its
    components. Merging duplicate symptoms by independent Bernoulli XOR convolution
    ``p' = p_1 (1 - p_2) + p_2 (1 - p_1)`` preserves the exact joint distribution ``P(s, l)``.
    """
    merged_probs: dict[tuple[tuple[int, ...], int], float] = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        if p <= 0.0:
            continue
        detectors: set[int] = set()
        obs_mask = 0
        for target in inst.targets_copy():
            if target.is_relative_detector_id():
                detectors.symmetric_difference_update((target.val,))
            elif target.is_logical_observable_id():
                obs_mask ^= 1 << target.val
        det_tuple = tuple(sorted(detectors))
        if not det_tuple and obs_mask == 0:
            continue
        key = (det_tuple, obs_mask)
        prev = merged_probs.get(key, 0.0)
        merged_probs[key] = prev * (1.0 - p) + p * (1.0 - prev)
    return [(dets, obs_mask, prob) for (dets, obs_mask), prob in merged_probs.items() if prob > 0.0]


def block_involution_error(
    probabilities: np.ndarray,
    *,
    exact_max_len: int = 20,
    dp_bins: int = 4096,
) -> tuple[float, bool]:
    """Compute ``0.5 * sum_u min(P(u), P(~u))`` for independent bits ``U_i ~ Bern(p_i)``.

    Returns ``(bound, is_exact)``. For ``k > exact_max_len`` with heterogeneous probabilities,
    uses a downward-quantized LLR dynamic program that is strictly conservative (never exceeds
    the exact involution Bayes risk).
    """
    probs = np.asarray(probabilities, dtype=np.float64)
    k = len(probs)
    if k == 0 or np.any((probs <= 0.0) | (probs >= 1.0)):
        return 0.0, True
    if k <= exact_max_len:
        u = np.arange(1 << (k - 1), dtype=np.int64)
        bits = ((u[:, None] >> np.arange(k - 1)) & 1).astype(bool)
        p_head, p_last = probs[:-1], probs[-1]
        p_u = np.prod(np.where(bits, p_head, 1.0 - p_head), axis=1) * (1.0 - p_last)
        p_bar = np.prod(np.where(bits, 1.0 - p_head, p_head), axis=1) * p_last
        return float(np.minimum(p_u, p_bar).sum()), True

    p_eff = np.minimum(probs, 1.0 - probs)
    if np.allclose(p_eff, p_eff[0], rtol=1e-12, atol=1e-15):
        p0 = float(p_eff[0])
        half = (k + 1) // 2
        val = float(binom.sf(half - 1, k, p0))
        if k % 2 == 0:
            val += 0.5 * float(binom.pmf(k // 2, k, p0))
        return val, True

    p_eff = np.clip(p_eff, 1e-15, 0.5)
    weights = np.log((1.0 - p_eff) / p_eff)
    total_weight = float(weights.sum())
    if total_weight == 0.0:
        return 0.5, True

    step = total_weight / float(dp_bins)
    w_int = np.floor(weights / step).astype(np.int64)
    threshold_int = math.ceil(0.5 * total_weight / step)
    max_sum = int(w_int.sum())
    if threshold_int >= max_sum:
        return 0.0, False

    dp = np.zeros(max_sum + 1, dtype=np.float64)
    dp[0] = 1.0
    cur_max = 0
    for pi, wi in zip(p_eff, w_int, strict=True):
        if wi == 0:
            continue
        nxt = dp[: cur_max + 1] * pi
        dp[: cur_max + 1] *= 1.0 - pi
        dp[wi : cur_max + 1 + wi] += nxt
        cur_max += int(wi)
    return float(dp[threshold_int + 1 :].sum()), False


@dataclass(frozen=True)
class PackingBoundResult:
    """Result of the disjoint logical coset-packing analytic lower bound."""

    lower_bound: float
    method: str
    exact_block_evaluation: bool
    observable_functional_mask: int
    num_blocks: int
    min_block_weight: int | None
    block_weights: list[int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "lower_bound": self.lower_bound,
            "method": self.method,
            "exact_block_evaluation": self.exact_block_evaluation,
            "observable_functional_mask": self.observable_functional_mask,
            "num_blocks": self.num_blocks,
            "min_block_weight": self.min_block_weight,
            "block_weights": list(self.block_weights),
        }


def _gf2_pack(
    det_ints: list[int],
    obs_masks: list[int],
    det_lens: list[int],
    weights: np.ndarray,
    avail_indices: list[int],
    *,
    max_blocks: int,
) -> list[tuple[int, list[int]]]:
    order = sorted(avail_indices, key=lambda i: (float(weights[i]), det_lens[i]))
    avail = set(order)
    blocks: list[tuple[int, list[int]]] = []
    while avail and len(blocks) < max_blocks:
        pivots: dict[int, tuple[int, int, int]] = {}
        found: tuple[int, list[int]] | None = None
        for idx in order:
            if idx not in avail:
                continue
            vec = det_ints[idx]
            comb = 1 << idx
            ob = obs_masks[idx]
            while vec:
                lead = (vec & -vec).bit_length() - 1
                if lead in pivots:
                    p_vec, p_comb, p_ob = pivots[lead]
                    vec ^= p_vec
                    comb ^= p_comb
                    ob ^= p_ob
                else:
                    pivots[lead] = (vec, comb, ob)
                    break
            if vec == 0 and ob != 0:
                chosen: list[int] = []
                tmp = comb
                while tmp:
                    lsb = tmp & -tmp
                    chosen.append(lsb.bit_length() - 1)
                    tmp ^= lsb
                found = (ob, chosen)
                break
        if found is None:
            break
        ob, chosen = found
        blocks.append((ob, chosen))
        avail.difference_update(chosen)
    return blocks


def _score_blocks(
    blocks: list[tuple[int, list[int]]],
    det_ints: list[int],
    obs_masks: list[int],
    probs: np.ndarray,
    num_obs: int,
    method: str,
) -> PackingBoundResult:
    if not blocks:
        return PackingBoundResult(0.0, "none", True, 0, 0, None, [])

    seen_indices: set[int] = set()
    epsilons: list[float] = []
    exact_flags: list[bool] = []
    for ob, idxs in blocks:
        det_xor = 0
        obs_xor = 0
        for idx in idxs:
            if idx in seen_indices:
                raise AssertionError("packed blocks must be pairwise mechanism-disjoint")
            seen_indices.add(idx)
            det_xor ^= det_ints[idx]
            obs_xor ^= obs_masks[idx]
        if det_xor != 0 or obs_xor != ob or obs_xor == 0:
            raise AssertionError("packed block must be an undetectable logical error")
        eps, is_exact = block_involution_error(probs[idxs])
        epsilons.append(eps)
        exact_flags.append(is_exact)

    functionals = {1 << b for b in range(num_obs)} | {(1 << num_obs) - 1} | {ob for ob, _ in blocks}
    functionals.discard(0)

    best_bound = 0.0
    best_alpha = 0
    best_active: list[int] = []
    for alpha in sorted(functionals):
        active = [k for k, (ob, _) in enumerate(blocks) if ((alpha & ob).bit_count() & 1) == 1]
        if not active:
            continue
        prod = 1.0
        for k in active:
            prod *= 1.0 - 2.0 * epsilons[k]
        bound = 0.5 * (1.0 - prod)
        if bound > best_bound:
            best_bound = bound
            best_alpha = alpha
            best_active = active

    weights = [len(blocks[k][1]) for k in best_active]
    return PackingBoundResult(
        lower_bound=float(best_bound),
        method=method if best_active else "none",
        exact_block_evaluation=all(exact_flags[k] for k in best_active),
        observable_functional_mask=best_alpha,
        num_blocks=len(best_active),
        min_block_weight=min(weights) if weights else None,
        block_weights=weights,
    )


def coset_packing_lower_bound(
    dem: stim.DetectorErrorModel,
    *,
    max_blocks: int = 96,
) -> PackingBoundResult:
    """Certifiable analytic lower bound on optimal DEM LER via disjoint logical coset packing.

    Because the optimal LER for any linear functional ``alpha(L)`` upper-bounds the full
    logical-class optimal LER, and conditioning on all mechanisms outside pairwise-disjoint
    undetectable logical operators ``Lambda_1, ..., Lambda_K`` decomposes ``P(alpha(L)=1 | S)``
    into an independent parity chain of 2-point coset involutions, we obtain:

        LER_ML(DEM) >= 0.5 * (1 - prod_{k=1}^K (1 - 2 * eps(Lambda_k)))

    where ``eps(Lambda_k) = 0.5 * sum_u min(P(u), P(~u))`` on the mechanism subset ``Lambda_k``.
    """
    if max_blocks < 1:
        raise ValueError(f"max_blocks must be positive, got {max_blocks}")
    items = merged_mechanisms(dem)
    num_obs = dem.num_observables
    if not items or num_obs == 0:
        return PackingBoundResult(0.0, "none", True, 0, 0, None, [])

    probs = np.array([prob for _, _, prob in items], dtype=np.float64)
    p_eff = np.clip(np.minimum(probs, 1.0 - probs), 1e-15, 0.5 - 1e-15)
    weights = np.log((1.0 - p_eff) / p_eff)

    det_ints: list[int] = []
    obs_masks: list[int] = []
    det_lens: list[int] = []
    for dets, ob, _ in items:
        mask = 0
        for d in dets:
            mask |= 1 << d
        det_ints.append(mask)
        obs_masks.append(ob)
        det_lens.append(len(dets))

    # Candidate A: Stim shortest graphlike logical packing, followed by GF(2) residual packing.
    avail_gl = {(dets, ob): i for i, (dets, ob, _) in enumerate(items) if len(dets) <= 2}
    hybrid_blocks: list[tuple[int, list[int]]] = []
    used: set[int] = set()
    while avail_gl and len(hybrid_blocks) < max_blocks:
        sub = stim.DetectorErrorModel()
        for (dets, ob), idx in avail_gl.items():
            targets = [stim.target_relative_detector_id(d) for d in dets]
            targets += [
                stim.target_logical_observable_id(b) for b in range(num_obs) if (ob >> b) & 1
            ]
            sub.append("error", probs[idx], targets)
        try:
            shortest = sub.shortest_graphlike_error(ignore_ungraphlike_errors=True)
        except ValueError:
            break
        if len(shortest) == 0:
            break
        chosen: list[int] = []
        xor_o = 0
        for inst in shortest:
            ds = tuple(sorted(t.val for t in inst.targets_copy() if t.is_relative_detector_id()))
            om = 0
            for t in inst.targets_copy():
                if t.is_logical_observable_id():
                    om ^= 1 << t.val
            idx = avail_gl.pop((ds, om))
            chosen.append(idx)
            used.add(idx)
            xor_o ^= om
        if xor_o != 0:
            hybrid_blocks.append((xor_o, chosen))

    had_graphlike_blocks = len(hybrid_blocks) > 0
    remaining = [i for i in range(len(items)) if i not in used]
    if remaining and len(hybrid_blocks) < max_blocks:
        hybrid_blocks.extend(
            _gf2_pack(
                det_ints,
                obs_masks,
                det_lens,
                weights,
                remaining,
                max_blocks=max_blocks - len(hybrid_blocks),
            )
        )

    res_a = _score_blocks(
        hybrid_blocks, det_ints, obs_masks, probs, num_obs, "hybrid_graphlike_gf2"
    )
    if not had_graphlike_blocks:
        return PackingBoundResult(
            lower_bound=res_a.lower_bound,
            method="pure_gf2" if res_a.num_blocks else "none",
            exact_block_evaluation=res_a.exact_block_evaluation,
            observable_functional_mask=res_a.observable_functional_mask,
            num_blocks=res_a.num_blocks,
            min_block_weight=res_a.min_block_weight,
            block_weights=res_a.block_weights,
        )

    pure_blocks = _gf2_pack(
        det_ints,
        obs_masks,
        det_lens,
        weights,
        list(range(len(items))),
        max_blocks=max_blocks,
    )
    res_b = _score_blocks(pure_blocks, det_ints, obs_masks, probs, num_obs, "pure_gf2")
    return res_a if res_a.lower_bound >= res_b.lower_bound else res_b
