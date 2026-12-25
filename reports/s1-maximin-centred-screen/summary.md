# S1 Measurement — Gate §327 Centred Numerator & Direct Ratio Screening (#2316)

- **Issue:** #2316
- **Git SHA at run:** `77f83dd5158419465aa863c131dc4eac17ee38c3`
- **Environment:** AMD Ryzen 7 4800H with Radeon Graphics · Python 3.14.6 · torch 2.15.0+cpu · 1 thread
- **Total runtime:** wall `173.11 s`, summed CPU `165.44 s` (budget: ≤ 30 min)
- **`benchmarks/s1/cases.py --check`:** exit `1` (expected mismatch on Windows torch 2.15.0+cpu per #2097; same-host comparisons only)

## Pre-registered Predictions (scored as run)

- **P1:** §327 (a) screens ≥ 1 candidate in at least one call → **FAIL** (0 candidates screened across all 7 calls).
- **P2:** §327 (a) + (b) screens ≥ 1 candidate in at least one call → **FAIL** (0 candidates screened across all 7 calls).
- **P3:** no candidate flagged by any rule has final weight > 1e-12 (all 4 runs) → **PASS** (0 flagged in all 4 runs).
- **P4:** in at least one call of S1-M1 I at `tol=1e-10`, `ε < min_i G₀(i)/T` for some candidate → **FAIL**.

## Per-Run Summary

| Run | Case | Crit | Tol | Reason | Iters | Certified Ratio | Calls | Wall (s) | CPU (s) | Flagged w>1e-12 (302 / 327a / 327ab) |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---|
| `S1-M1_I_1e-6` | S1-M1 | I | `1e-06` | `certified` | 68 | `0.999999801942` | 1 | 25.55 | 25.44 | 0 / 0 / 0 |
| `S1-M2_A_1e-6` | S1-M2 | A | `1e-06` | `certified` | 64 | `0.999999212793` | 2 | 62.09 | 61.72 | 0 / 0 / 0 |
| `S1-M1_I_1e-8` | S1-M1 | I | `1e-08` | `max_iter` | 213 | `0.999999948705` | 2 | 31.62 | 31.52 | 0 / 0 / 0 |
| `S1-M1_I_1e-10` | S1-M1 | I | `1e-10` | `max_iter` | 400 | `0.999999869153` | 2 | 45.95 | 45.73 | 0 / 0 / 0 |

## Per-Call Screening Diagnostics

| Run | Call | Candidates | K₊ | Scr §302 | Scr §327(a) | Scr §327(a+b) | K₊ min §302 | K₊ min §327(a) | K₊ min §327(a+b) | `ε = G/T` | `min G₀/T` | `n(max q<1)` | Reached |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `S1-M1_I_1e-6` | 0 | 100001 | 60 | 0 | 0 | 0 | 1687.42 | 1687.42 | 1687.42 | `2.372e-05` | `2.706e-16` | 6950 | no |
| `S1-M2_A_1e-6` | 0 | 1000001 | 60 | 0 | 0 | 0 | 1509.15 | 1509.15 | 1509.15 | `1.518e-05` | `8.006e-16` | 72288 | no |
| `S1-M2_A_1e-6` | 1 | 63367 | 60 | 0 | 0 | 0 | 2881.89 | 2881.89 | 2881.89 | `3.117e-06` | n/a | 0 | no |
| `S1-M1_I_1e-8` | 0 | 100001 | 60 | 0 | 0 | 0 | 1687.42 | 1687.42 | 1687.42 | `2.367e-05` | `2.718e-18` | 6950 | no |
| `S1-M1_I_1e-8` | 1 | 7245 | 60 | 0 | 0 | 0 | 3031.56 | 3031.56 | 2150.75 | `5.114e-08` | n/a | 0 | no |
| `S1-M1_I_1e-10` | 0 | 100001 | 60 | 0 | 0 | 0 | 1687.42 | 1687.42 | 1687.42 | `2.367e-05` | `2.718e-22` | 6950 | no |
| `S1-M1_I_1e-10` | 1 | 7052 | 60 | 0 | 0 | 0 | 3031.49 | 3031.49 | 2860.51 | `1.307e-07` | n/a | 0 | no |

## Findings

- On all 4 S1 runs (7 screening calls total), §327 (a) and §327 (a) + (b) screen 0 candidates. The §327 (b) direct ratio bound strictly lowers the K₊ minimum statistic on the active-set second calls of `S1-M1_I_1e-8` (`3031.56 → 2150.75`) and `S1-M1_I_1e-10` (`3031.49 → 2860.51`), but remains > 2000× above the screening threshold of 1.
- The §327 (c) gap threshold `min_i G₀(i)/T` is `2.706e-16` (`tol=1e-6`), `2.718e-18` (`tol=1e-8`), and `2.718e-22` (`tol=1e-10`) on S1-M1 I call 0, and `8.006e-16` on S1-M2 A call 0 — many orders of magnitude below `ε = G/T` (and on call 1 no candidate has `max q < 1`).
- Safety holds: 0 candidates flagged by any rule have final weight > 1e-12.

## Next Change to Try

- Because the S1 K₊ minimum statistic is dominated by the condition-number factor `κ_k` inside `c_k` and `ρ_{k,i}` (at `K = 60`, active-set iterates stay far above 1), screening rules that depend on the worst-case eigenvalue ratio `κ_k` will not trigger on S1-M1/M2. A screening rule that uses the per-candidate Mahalanobis / whitened quadratic form directly without multiplying by `κ_k` (or a tighter KKT-gap bound from a warm-started solver) would be needed to test screening on S1.

## LF SHA-256

- `run.py`: `1d8bee09920d908ef15efdf09b9d0702b13319bf89e5ef3819b75cc60d2aa3f9`
- `results.json`: `bef65b34a0886c0bced22aff7fe9c684780fb541b55b7df6ed9822d2be2ffe13`
