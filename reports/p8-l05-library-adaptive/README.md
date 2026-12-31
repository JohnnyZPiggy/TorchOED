# P8 / L05 — Library Adaptive Lanczos Path (No Reorth.) vs #2527 DGKS (#2562)

## Question
Does the library adaptive path `sensor_logdet_bounds(quad_tol=...)` (`_lanczos_logdet_quad_counts`, merged `12c25a40`, no reorthogonalisation) keep containment, equal accuracy (finite ordered intervals with width `<= eta` / `2*eta`), and the RADAU-GO matvec counts (`<= 1.25x` of #2527) on the same frozen swap bases (`B1`, `B2`, `L1`, `L2`)?

## Decision
- **Decision:** **LIBRARY-REORTH-NEEDED**
- **Failing rows & failure type:** `B2 (eps = 0.5)` (`nonfinite/unordered`: `comp = 308`, `pair = 163`) and `B2 (eps = 0.1)` (`nonfinite/unordered`: `comp = 385`, `pair = 261`), where component bounds invert slightly (`L > U` by up to `O(1e-10)`, exceeding the `1e-12 * max(1, |lo|, |hi|)` ordering tolerance).
- **Passing dimensions across all 8 rows (6 272 pair evaluations):** `0` containment violations (tolerance `1e-9 * max(1, |truth|)`; max margin `4.786e-10`), `0` component or pair width failures, `0` cap-stalled runs (`lanczos_steps = n` without meeting width), and primary matvec ratios `0.8578x–0.9744x` (all `<= 1.25x` of #2527).
- **Measured `probe.py` git SHA:** `c036217ff866cc10cca348025235c261f1cc31d8` (clean tree; `docs/P8_GATE.md` §345 SHA-256 `c0cc81c6b095f177bb27f7c1b3d8a48ab5150a89c3fa445b93d281692fbfe21e`).
- **Host & runtime:** Windows-11-10.0.26300-SP0, AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD, Python 3.14.6, torch 2.15.0+cpu. Wall: `171.9819 s`, summed CPU: `1366.4844 s`.
- **Seeds:** probes `33700`, swaps `100000 + 10000*f + 1000*q + j (r=4, j=1..49)`.

## Scope Note (Amendment A1)
This comparison is of **complete paths** (library: `k+1`-node Radau with trailing `beta`, individual trace bounds `Lam_X = sigma^{-2} sum_{a in S} ||u_a||^2`, min with Gauss, no reorthogonalisation; #2527: common `u_pair`, full DGKS reorthogonalisation). A failure alone therefore does **not** attribute the cause solely to lost orthogonality (on rank-8 `B2`, invariant-subspace breakdown and singular-Jacobi fallback also interact with interval ordering). All float64 results are **CONDITIONAL** (no outward interval rounding).

## Results per `(base, eps)` (49 Neighbours x 16 Probes = 784 Pair Evaluations; Primary Numerator = `49 * M_A + sum_j M_{Q_j}`)
| Base | `eps` | Primary matvecs | #2527 adapt | Primary / #2527 | Cached matvecs | Cached / #2527 | Steps med / max | Cap-stalled (A / Q) | Cont. viol. | Comp unord. / wfail | Pair unord. / wfail | Max pair width | Row |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| B1 | 0.5 | 9456 | 11024 | 0.8578 | 4848 | 0.4398 | 6.0 / 7 | 0 / 0 | 0 | 0 / 0 | 0 / 0 | 5.3745e-02 | PASS |
| B1 | 0.1 | 10393 | 11996 | 0.8664 | 5257 | 0.4382 | 7.0 / 8 | 0 / 0 | 0 | 0 / 0 | 0 / 0 | 1.2120e-02 | PASS |
| B2 | 0.5 | 13665 | 15233 | 0.8971 | 6945 | 0.4559 | 9.0 / 9 | 0 / 0 | 0 | 308 / 0 | 163 / 0 | 4.3617e-02 | FAIL (nonfinite/unordered) |
| B2 | 0.1 | 13936 | 15504 | 0.8989 | 7072 | 0.4561 | 9.0 / 9 | 0 / 0 | 0 | 385 / 0 | 261 / 0 | 6.0224e-03 | FAIL (nonfinite/unordered) |
| L1 | 0.5 | 10733 | 12301 | 0.8725 | 5453 | 0.4433 | 7.0 / 7 | 0 / 0 | 0 | 0 / 0 | 0 / 0 | 6.0539e-02 | PASS |
| L1 | 0.1 | 11523 | 13091 | 0.8802 | 5859 | 0.4476 | 7.0 / 8 | 0 / 0 | 0 | 0 / 0 | 0 / 0 | 1.2098e-02 | PASS |
| L2 | 0.5 | 55500 | 57068 | 0.9725 | 28428 | 0.4981 | 35.0 / 38 | 0 / 0 | 0 | 0 / 0 | 0 / 0 | 6.1273e-02 | PASS |
| L2 | 0.1 | 59763 | 61331 | 0.9744 | 30627 | 0.4994 | 38.0 / 41 | 0 / 0 | 0 | 0 / 0 | 0 / 0 | 1.2147e-02 | PASS |

## Tolerances
- Containment: `1e-9 * max(1, |truth|)` (truth `z^T (log Q - log A) z` by dense `eigh`).
- Ordering and width: `1e-12 * max(1, |lo|, |hi|)` (`L <= U` and `U - L <= eta = eps/16` per component; `U_pair - L_pair <= 2*eta = eps/8` per pair).

## Bundled Gate Commit
- Appended §345 (`[Math] #2534`) byte-identically to `docs/P8_GATE.md` (whole-file LF SHA-256 `c0cc81c6b095f177bb27f7c1b3d8a48ab5150a89c3fa445b93d281692fbfe21e`).

## Next Question
Inspect the `B2` invariant-subspace breakdown / singular-Jacobi path in `_lanczos_logdet_quad_counts` (and whether selective reorthogonalisation or explicit ordering/breakdown clamping resolves the `O(1e-10)` `L > U` inversions on `B2`) before recommending a library default `quad_tol`.
