# Certificates

Every certificate in this repository states: the noise model, the code, the decoder class,
its assumptions, and whether the bound is **exact**, **numerical** or **analytic**
(README Section 8).

## Tier 1: exact maximum likelihood (implemented, M1)

- **Statement.** For a detector error model (DEM) of independent error mechanisms,
  `ExactMLDecoder` (`src/qec_certify/decoders/ml_exact.py`) computes the exact joint
  distribution `P(s, l)` of the syndrome `s` and the logical class `l`, predicts
  `argmax_l P(s, l)` for every syndrome, and reports
  `optimal_logical_error_rate = sum_s (P(s) - max_l P(s, l))`. No decoder that sees only
  `s` can have a lower logical error rate under that DEM.
- **Kind.** Exact, up to float64 rounding. It is not a sampled estimate.
- **Noise models covered.** Anything Stim can express as a DEM of independent mechanisms.
  Validated on code-capacity depolarizing, biased Pauli and nearest-neighbour correlated
  noise (`qec_certify.noise`), where the DEM reproduces the Pauli channels exactly: it
  agrees with a composition of the models' own channel tables over all `4^n` Pauli errors
  (`tests/test_noise.py`). Channels with no exact form as independent X, Y, Z errors (e.g.
  biased noise with `eta = 0`) are rejected by Stim rather than approximated.
- **Codes covered.** Limited by memory: `2^(D+L)` float64 entries for `D` detectors and
  `L` observables (the default cap is `D + L <= 26`). This includes the d=3 and d=5 rotated
  surface codes under code-capacity noise, and small repetition codes.
- **Validation (tests/test_ml_exact.py).** Agrees with literal enumeration of all `2^M`
  mechanism configurations (repetition codes, random DEMs), and with enumeration of all
  `4^n` physical Pauli errors (d=3 surface code, both bases). The d=3 repetition-code LER
  matches the closed form.
- **Assumptions and caveats.** The DEM must describe the noise faithfully. Optimality is
  over decoders that see this syndrome for a single shot, relative to the stated noise
  model. It says nothing about other noise models or about hardware.

## Tier 1, beyond the table: exact ML per shot (implemented)

- **Statement.** `SweepMLDecoder` (`src/qec_certify/decoders/ml_sweep.py`) computes
  `P(s, l)` exactly for the observed syndrome `s` of each shot and predicts
  `argmax_l P(s, l)`, the same decision as the full table, without tabulating all `2^D`
  syndromes. It contracts the DEM's tensor network along a sweep: mechanisms are applied one
  at a time to the joint distribution of the *open* detectors (touched by processed and
  unprocessed mechanisms) and the observables, and each detector is conditioned on its
  observed value right after its last mechanism.
- **Kind.** The decoder is exactly ML (up to float64 rounding; all terms are non-negative,
  so there is no cancellation). Its LER is *sampled*, so statements about it carry Wilson
  intervals; it is not an exact LER like `optimal_logical_error_rate`.
- **Codes covered.** Cost per shot is `O(M 2^(w + L))` for frontier width `w`. For the
  rotated surface code under code-capacity noise a column-by-column sweep gives `w <= d + 3`
  (tested for d=3 to 9), so d=11 costs about `2^15` numbers per shot. Two-qubit errors on
  horizontal neighbours tie three columns of checks together and widen the frontier to
  about `2 d + 2` (12 at d=5, 16 at d=7), so correlated noise stops at d=7 in practice.
- **Validation (tests/test_ml_sweep.py).** `log P(s, l)` agrees with the full table to
  `1e-11` on every d=3 syndrome (both bases, also under biased and correlated noise), on
  repetition codes and random DEMs, and on sampled d=5 syndromes. With the shared tie rule
  (`TIE_RTOL`) the two decoders make the same decision on every syndrome.
- **Assumptions and caveats.** As for the table: the DEM must describe the noise, and
  optimality is relative to that DEM.

## Tier 2: analytic bounds and certificate manifests (implemented, M5)

Tier 2 bounds live in `src/qec_certify/bounds/` and apply to **arbitrary detector error
models** of independent mechanisms—including code-capacity structured noise, circuit-level
surface codes beyond Tier 1 tractability, and hypergraph qLDPC DEMs—without needing syndrome
enumeration or exponential tensor contraction.

### Tier 2A: disjoint coset-packing involution lower bound (`coset_packing_lower_bound`)

- **Statement.** Let the merged DEM error mechanisms `(e_1, ..., e_{M'})` have independent
  firing probabilities `p_1, ..., p_{M'}` after XOR-convolving duplicate `(detectors, observables)`
  symptoms (`merged_mechanisms`). Suppose `Lambda_1, ..., Lambda_K` are **pairwise
  mechanism-disjoint** subsets of mechanisms such that each `Lambda_k` has zero net detector
  syndrome (`s(Lambda_k) = 0`) and non-zero logical flip `o_k != 0`. For any non-zero
  observable linear functional `alpha in {0, 1}^L \ {0}` whose odd-parity subset of blocks is
  `A(alpha) = {k : popcount(alpha & o_k) is odd}`:
  1. Predicting the full logical class `L` is at least as hard as predicting the scalar bit
     `alpha(L)`, so `LER_ML(DEM) >= LER_ML(alpha; DEM)`.
  2. Conditioning the optimal decoder on the outcome of all mechanisms outside
     `union_{k in A(alpha)} Lambda_k` and on the per-block coset pairs `{u, ~u}` inside each
     block `Lambda_k` yields independent binary random variables `Z_k ~ Bern(eps_k)` flipped by
     the coset involution `u <-> ~u` (`u XOR 1^{|Lambda_k|}`), where
     `eps_k = 0.5 * sum_{u in {0,1}^{|Lambda_k|}} min(P(u), P(~u))`.
  3. Because the parity XOR_{k in A(alpha)} Z_k flips `alpha(L)` with zero syndrome change and
     achieves Bayes error `0.5 * (1 - prod_{k in A(alpha)} (1 - 2 eps_k))`, any decoder viewing
     only `S` satisfies:

     `LER_ML(DEM) >= 0.5 * (1 - prod_{k in A(alpha)} (1 - 2 * eps(Lambda_k)))`.

- **Block involution evaluation (`block_involution_error`).**
  - Exact enumeration over `2^(|Lambda|-1)` involution pairs for `|Lambda| <= 20`.
  - Exact binomial tail (`scipy.stats.binom`) when all probabilities in `Lambda` are equal.
  - Provably conservative downward-quantized LLR dynamic programming (`dp_bins = 4096`) when
    `|Lambda| > 20` with heterogeneous probabilities: LLR weights `w_i` are floored and the
    half-sum threshold is ceiled, so `exact_block_evaluation: false` guarantees `bound <= exact`.
- **Packing construction.** Evaluates two deterministic greedy disjoint packers and picks the
  tighter valid functional `alpha`:
  - `hybrid_graphlike_gf2`: iteratively extracts shortest graphlike logical errors via
    `stim.DetectorErrorModel.shortest_graphlike_error`, then packs remaining residual mechanisms
    with GF(2) weighted basis elimination.
  - `pure_gf2`: GF(2) weighted basis elimination directly over all mechanisms (handles arbitrary
    hypergraph qLDPC DEMs where graphlike paths do not exist).
- **Kind.** Analytic lower bound (`exact_block_evaluation` records whether every packed block
  used exact `eps_k` or conservative DP). Valid for every DEM of independent mechanisms.
- **Validation and tightness (`runs/bounds_benchmark/bounds.json`).**
  - **Repetition codes (`d=3, 5, 7`, `p=0.02..0.48`)**: matches `ExactMLDecoder` to float64
    rounding (`LB / ML = 1.000000000000`), because a single logical block covers the full code.
  - **Rotated surface code capacity**: recovers `28.6%–35.2%` of `ExactML` on `d=3` depolarizing
    (`p=0.005..0.10`), `26.9%` on `d=3` biased (`eta=10`), `41.7%` on `d=3` correlated (`c=0.5`),
    `6.65%–8.89%` on `d=5` depolarizing, and `5.76%` of sampled `SweepML` on `d=7, p=0.05`.
  - **Circuit-level surface codes (`p=0.005`, `R=d`)**: recovers exact fault distance
    `min_block_weight = d` (`3, 5, 7`) with `LB = 1.49e-03, 7.23e-05, 3.08e-06`.
  - **qLDPC reference DEMs**: recovers `min_block_weight = 4` on `bb18_d3_p003` (`LB = 1.50e-04`)
    and `min_block_weight = 12` (34 disjoint logical blocks) on `bb144_d12_p0005` in `2.50 s`
    (`LB = 4.09e-10`).
- **Assumptions and caveats.** Assumes independent DEM mechanisms faithfully describe the
  channel. Because disjoint packing excludes overlapping logical paths and combinatorial
  entropic multiplicity, `LB / ML` loosens rapidly as code distance `d` grows (`~0.3` at `d=3`,
  `~0.07` at `d=5`, `~0.06` at `d=7`, `~1e-10` at `d=12` gross). It certifies a strict floor,
  not a tight asymptotic estimate at large distance.

### Tier 2B: DEM syndrome-nullity Fano lower bound (`dem_fano_lower_bound`)

- **Statement.** For the `M'` merged independent mechanisms `E -> (S, L)` with GF(2) map rank
  `r <= D + L` and kernel dimension `nullity = M' - r`, the entropy chain rule gives
  `H(E) = H(S) + H(L | S) + H(E | S, L) <= D + H(L | S) + nullity`. Inverting Fano's inequality
  `h_2(P_e) + P_e log2(2^L - 1) >= max(0, H(E) - D - nullity)` monotonically over
  `[0, 1 - 2^(-L)]` yields a strict analytic lower bound on `LER_ML(DEM)`.
- **Kind.** Analytic information-theoretic lower bound (`invert_fano_lower_bound`).
- **Scope and caveats.** Non-trivial in high-noise / low-nullity regimes (e.g. repetition codes at
  `p >= 0.40`: `0.113` at `d=3, p=0.40`; `0.117` at `d=5, p=0.48`), but equals `0.0` at
  sub-threshold error rates on degenerate surface/qLDPC codes where `nullity > 0` absorbs the
  low-rate mechanism entropy `H(E)`. `analytic_lower_bound(dem)` returns `max(Tier 2A, Tier 2B)`.

### Capacity reference: i.i.d. hashing margin (`code_capacity_hashing_reference`)

- **Statement.** Computes `code_rate = 1 / n` vs the single-qubit i.i.d. hashing rate
  `1 - H(E_a)` from `qec_certify.noise.describe`.
- **Assumptions and caveats.** Marked `asymptotic_capacity_reference` (`iid_exact: true` only when
  `neighbour_mutual_information_bits == 0`). It is a code-capacity reference rate, not a
  finite-size or circuit-level lower bound.

### Certificate manifest schema (`build_certificate`)

Every certificate issued by `qec_certify.bounds.build_certificate` records:
- `code`, `noise`, `dem_summary`, and explicit `assumptions`;
- `lower_bound` (`analytic_lower_bound` breakdown across `coset_packing` and `dem_fano`);
- optional `exact_ml_reference` (`exact_full_table` or `sampled_exact_ml_decoder`);
- optional `achieved` (decoder name, LER, sampling `kind`, and Wilson `ci_low`/`ci_high`);
- `optimality_gaps` (`achieved_minus_analytic_lower`, `achieved_over_analytic_lower`, and exact
  ratios when Tier 1 reference is available).
