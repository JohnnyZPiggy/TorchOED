# S1-M2 Maximin I CPU Phase Profile (#2319)

- **Host:** `AMD Ryzen 7 4800H with Radeon Graphics` (WSL Linux x86-64), Python `3.13.16`, PyTorch `2.15.0+cpu`, `torch.set_num_threads(1)`.
- **Total script time:** **307.35 s wall** / **281.72 s CPU** (within the 30-min cap).
- **Frozen S1 check (`benchmarks/s1/cases.py --check`):** S1-A1/A2/A3 `[OK]`; S1-M1/M2 `[MISMATCH]` on AMD AVX2 per #2097 (exact output in `results.json`).
- **Warm-up:** one discarded `S1-M1` maximin I run before timed measurements.
- **Matrix `B`:** `B_k = I₂ + 0.5·e₁e₁ᵀ`, `maximin_design(F, "I", B=B, method="interior", screen=True)`, lazy on (default `_LAZY_MIN_M`).
Not comparable 1:1 with #2287 (Colab, verified inputs): S1-M2 I there 220.590 s, 112 iterations, lazy_evals [1000001, 78911, 52964]; here 255.787 s, 229 iterations, [1000001, 79073, 52066] on bit-different (MISMATCH) inputs. The phase shares, not absolute seconds, are the result.

## Pre-registered Predictions (copied from Issue #2319)

- **P1:** `_maximin_locals` is ≥ 40 % of S1-M2 I wall.
- **P2:** the certified I ratio pass (`_maximin_ratio_certified_i`) is ≥ 10 % of S1-M2 I wall.
- **P3:** all scan rounds together (initial + lazy) are ≤ 25 % of S1-M2 I wall.

### Verdicts

- **P1:** **HIT** — `_maximin_locals` is **78.2%** of S1-M2 I wall (`200.091 s` / `255.787 s`).
- **P2:** **MISS** — `_maximin_ratio_certified_i` is **7.2%** of S1-M2 I wall (`18.473 s` / `255.787 s`).
- **P3:** **HIT** — all scan rounds together are **3.6%** of S1-M2 I wall (`9.170 s` / `255.787 s`).

## S1-M2 Phase Split (`m = 1,000,001`)

`reason = certified`, `iterations = 229`, `ratio_bound_certified = 0.9999993832008062`, `worst_efficiency_lower = 0.6171698142344128`, `lazy_evals = [1000001, 79073, 52066]`.

| Phase | Time (s) | Calls | % of wall |
|---|---:|---:|---:|
| `_maximin_locals` | 200.091 | 1 | 78.2% |
| active-set `solve_sub` | 24.967 | 3 | 9.8% |
| initial full scan (`_maximin_evaluate`) | 8.562 | 1 | 3.3% |
| later scan rounds (lazy / `idx0` + `idx1`) | 0.609 | 4 | 0.2% |
| `_maximin_screen_i` | 0.841 | 2 | 0.3% |
| `_maximin_ratio_certified_i` | 18.473 | 1 | 7.2% |
| `_maximin_lazy_upper` | 0.258 | 2 | 0.1% |
| `_score_envelope` | 0.002 | 3 | 0.0% |
| Other outer overhead (residual) | 1.986 | — | 0.78% |
| **Total wall** | **255.787** | — | **100.0%** |
| CPU seconds (`process_time`) | 236.373 | — | — |

Note: `phase_sum = 253.802 s`, residual = `1.986 s` (**0.78%**, within 2%).

### S1-M2 Individual Outer Scan Calls

| Call | Kind | `n_eval` | Time (s) | % of wall |
|---:|---|---:|---:|---:|
| 1 | `scan_initial_full` | 1,000,001 | 8.562 | 3.3% |
| 2 | `scan_lazy_rounds` | 221 | 0.015 | 0.0% |
| 3 | `scan_lazy_rounds` | 79,073 | 0.352 | 0.1% |
| 4 | `scan_lazy_rounds` | 420 | 0.021 | 0.0% |
| 5 | `scan_lazy_rounds` | 52,066 | 0.220 | 0.1% |

## S1-M1 Phase Split (`m = 100,001`)

`reason = certified`, `iterations = 26`, `ratio_bound_certified = 0.9999999877985707`, `worst_efficiency_lower = 0.6171698808831104`, `lazy_evals = [100001, 7137]`.

| Phase | Time (s) | Calls | % of wall |
|---|---:|---:|---:|
| `_maximin_locals` | 18.629 | 1 | 82.8% |
| active-set `solve_sub` | 1.474 | 2 | 6.5% |
| initial full scan (`_maximin_evaluate`) | 0.674 | 1 | 3.0% |
| later scan rounds (lazy / `idx0` + `idx1`) | 0.053 | 2 | 0.2% |
| `_maximin_screen_i` | 0.065 | 1 | 0.3% |
| `_maximin_ratio_certified_i` | 1.458 | 1 | 6.5% |
| `_maximin_lazy_upper` | 0.034 | 1 | 0.1% |
| `_score_envelope` | 0.001 | 2 | 0.0% |
| Other outer overhead (residual) | 0.114 | — | 0.51% |
| **Total wall** | **22.501** | — | **100.0%** |
| CPU seconds (`process_time`) | 20.713 | — | — |

### S1-M1 Individual Outer Scan Calls

| Call | Kind | `n_eval` | Time (s) | % of wall |
|---:|---|---:|---:|---:|
| 1 | `scan_initial_full` | 100,001 | 0.674 | 3.0% |
| 2 | `scan_lazy_rounds` | 239 | 0.015 | 0.1% |
| 3 | `scan_lazy_rounds` | 7,137 | 0.038 | 0.2% |

## Next change to try

Target **`_maximin_locals`** — the single largest phase on S1-M2 I at **`200.091 s` (`78.2%` of wall)**.

## Report File LF SHA-256

- `reports/s1-m2-i-phase-profile/run.py`: `ed335251d5a863ca432908c12bd4be7315323dd14ddb86dd82eecafa1bdb544e`
- `reports/s1-m2-i-phase-profile/results.json`: `b2f585d64c2b01224c966d7422176ee8e8380ec2ef63e38bcd5a6feefd69be46`
- `reports/s1-m2-i-phase-profile/summary.md`: `<self>`
