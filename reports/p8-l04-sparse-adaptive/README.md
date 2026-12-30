# P8 / L04 — Safely Screened Adaptive CG at the Sparse Integer Iterate (#2492)

## Question & Decision
- **Decision:** **GO** — on S3 at the `sensor_round` sparse integer iterate (`k = 10` of `m = 300`), adaptive safely screened CG achieves A/U matvec ratios `0.4845`, `0.4820`, and `0.4796` (all <= `0.50`) across `tau in (0.01, 0.0001, 1e-06)`, screening `280/300` (`93.33%`) of columns.
- **Git SHA (`probe.py`, stacked on PR #2506):** `badb2d029f4f129fc06dc50f62a99d7756e268d0`.
- **Host:** Windows-11-10.0.26300-SP0, AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD, Python 3.14.6, torch 2.15.0+cpu. Wall: `0.754 s`, summed CPU: `5.875 s`.

## Sparse Integer Iterates (`sensor_round`)
| Case | n | m | k | sigma | `subset` | `round_start` | `swaps` | `G_big(w_int)` | `G_small(w_int)` | `G_small - G_big` |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|
| S2 | 8 | 12 | 3 | 0.707107 | `[1, 5, 9]` | greedy | 0 | 3.746767653093e+01 | 3.746767653093e+01 | 7.105e-15 |
| S3 | 200 | 300 | 10 | 0.01 | `[0, 2, 28, 64, 134, 164, 183, 195, 212, 254]` | greedy | 0 | 1.513552878952e+06 | 1.513552878953e+06 | 5.632e-07 |

## Adaptive (A) vs Uniform (U) Matvec Ratios
| Case | Target `tau` | U `cg_tol` | U matvecs | A matvecs | A rounds | A safe frac | A/U ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| S2 | 1e-02 | 1e-01 | 40 | 28 | 9 | 50.00% | 0.7000 |
| S2 | 1e-04 | 1e-02 | 45 | 30 | 10 | 50.00% | 0.6667 |
| S2 | 1e-06 | 1e-02 | 45 | 30 | 10 | 50.00% | 0.6667 |
| S3 | 1e-02 | 1e-02 | 3234 | 1567 | 177 | 93.33% | 0.4845 |
| S3 | 1e-04 | 1e-03 | 3251 | 1567 | 177 | 93.33% | 0.4820 |
| S3 | 1e-06 | 1e-04 | 3267 | 1567 | 177 | 93.33% | 0.4796 |

## Oracles
- **O1 (validity `G_bar >= G_big(w_int) - 1e-12` at every uniform tol, adaptive round, and termination true residual):** PASS (`0` violations).
- **O2 (uniform rows equal library `sensor_gap_bound` to `1e-12`):** PASS (`max_diff = 0.000e+00`).
- **O3 (S1 §198(e) exact `Fraction` oracle at `w = (0, 1, 0, 1)`):** PASS (`det(B) = 7`, `Psi = 1.945910149055`, `g = ['5/7', '3/7', '5/7', '5/7']`, `7` rounds, `o3_violations = 0`).

## Next Question
Joint design–solve refinement where the iterate changes between rounds: what CG state and column bounds can be reused vs what must be recomputed when `w` changes?
