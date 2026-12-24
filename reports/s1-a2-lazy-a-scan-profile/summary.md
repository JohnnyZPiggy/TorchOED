# S1-A2 `_lazy_a_scan` Residual Profile (#2296)

- **Code SHA run:** `fdba0026df48f9299914a35655be7c257f7e55b9`
- **Host / environment:** WSL Linux `AMD Ryzen 7 4800H with Radeon Graphics`, Python `3.13.16`, PyTorch `2.15.0+cpu`, `torch.set_num_threads(1)` (`~/venv-s1-cpu/bin/python`).
- **Frozen S1 check (`benchmarks/s1/cases.py --check`):** `S1-A1 [OK]`, `S1-A2 [OK]`, `S1-A3 [OK]`; `S1-M1`/`S1-M2` `[MISMATCH]` on AMD AVX2 per #2097 (exact output in `results.json`).
- **Total script time:** **47.282 s wall** / **38.406 s CPU** (within the 30-min cap).
- **Solve timings (`m = 100,000`, `4,041` iterations, `4,042` scan calls):**
  - Unprofiled: `13.613 s` wall / `12.596 s` CPU
  - Profiled: `13.143 s` wall / `12.172 s` CPU
  - Weight equality: `torch.equal(prof_weights, unprof_weights) == True`
- **Comparison of `(b)` against #2290 (`reports/s1-a2-lazy-a-cost/results.json`):**
  - `(b)` total here: **`2.716 s`** (`_lazy_eps_a` `0.259 s`, `torch.linalg.solve` `0.278 s`, `_lazy_eps_rho` `2.179 s`)
  - `(b)` total in #2290: **`2.144 s`** (`_lazy_eps_a` `0.210 s`, `torch.linalg.solve` `0.214 s`, `_lazy_eps_rho` `1.398 + 0.322 = 1.720 s`)
  - Difference: **+26.7 %** (outside 25 %: `_lazy_eps_a` +23.3 %, `solve` +29.9 %, `_lazy_eps_rho` +26.7 %; overall unprofiled wall also higher at `13.61 s` vs `9.27 s` in #2290 due to host load/frequency variation and wrapper/WSL scheduling).

## Pre-registered Predictions (copied before results)

- **P1:** parts (c) + (e) + (f) together are ≥ 50 % of the #2290 residual-equivalent (`_lazy_a_scan` total minus (b)).
- **P2:** the median `cand.numel()` per lazy step is ≤ 1 % of m.
- **P3:** full rescans (f) take ≥ 30 % of the `_lazy_a_scan` total.

## `_lazy_a_scan` Breakdown (4,042 calls)

| Part | Seconds | % of `_lazy_a_scan` | Description |
|---|---:|---:|---|
| (a) Setup | 0.543 | 5.8% | `cholesky_inverse`, `B @ M`, two `matrix_norm` calls |
| (b) `_lazy_eps_a` + `solve` + `_lazy_eps_rho` | 2.716 | 28.7% | `0.259` + `0.278` + `2.179` s (#2290 check: `2.144 s`, +26.7%) |
| (c) `W0` `solve_triangular` + score | 1.929 | 20.4% | `F[idx0]` solve and score before `nonzero` |
| (d) Filter `nonzero` + `unique(cat(...))` | 1.498 | 15.9% | candidate filter and merge with `idx0` |
| (e) `Wc` `solve_triangular` + score + `keys[cand]=` | 1.036 | 11.0% | lazy candidate solve, score, key update |
| (f) Full rescans | 0.068 | 0.7% | all-`F` `solve_triangular` + score (2 calls) |
| Other / overhead | 1.655 | 17.5% | `idx0` build, margin arithmetic, `searchsorted`, argmax/argmin, wrapper gaps |
| **Total `_lazy_a_scan`** | **9.446** | **100.0%** | residual-equivalent (`total - b`) = `6.731 s` |

## Candidate Size & Full-Rescan Counts

- **Lazy steps (`cand.numel()` recorded):** `4,040`
  - min: `47`
  - median: **`47.0`** (`0.047%` of `m = 100,000`)
  - max: `42,540`
  - sum: `1,518,153`
- **Full rescans (`2` total):**
  - `keys is None`: `1`
  - failed margin (`one_plus_eta > 2.0` or non-finite): `0`
  - `idx.numel() > m // 2`: `1`

## Prediction Results

- **P1:** **MISS** — `(c + e + f) / (scan_total - b) = (1.929 + 1.036 + 0.068) / 6.731 = 0.4508` (`45.1% < 50%`).
- **P2:** **HIT** — `median(cand.numel()) / m = 47.0 / 100,000 = 0.00047` (`0.047% <= 1%`).
- **P3:** **MISS** — `f / scan_total = 0.068 / 9.446 = 0.0072` (`0.72% < 30%`).

## Next change to try

The single largest part inside `_lazy_a_scan` is **`(b)` (`_lazy_eps_a` + `solve` + `_lazy_eps_rho`: `2.716 s`, 28.7%, dominated by `_lazy_eps_rho` at `2.179 s`, 23.1%)** — this certification cost is **not** paid in full by the uncertified run (which replaces `_lazy_eps_a`/`_lazy_eps_rho` with trivial constants plus a bare `svdvals(X)`). Among the parts **paid by the uncertified run too**, the single largest measured part is **`(c)` `W0` `solve_triangular` on `F[idx0]` + score (`1.929 s`, 20.4%)**, followed by `(d)` `nonzero` + `unique(cat)` (`1.498 s`, 15.9%) and `(e)` `Wc` (`1.036 s`, 11.0%).
