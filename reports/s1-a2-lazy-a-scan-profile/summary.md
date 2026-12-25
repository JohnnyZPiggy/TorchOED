# S1-A2 `_lazy_a_scan` Residual Profile (#2296)

- **Code SHA run:** `92865fda14ce35e60dc7a5429930bb65f0c14a72` (plus timer `(c)/(d)` boundary fix)
- **Host / environment:** WSL Linux `AMD Ryzen 7 4800H with Radeon Graphics`, Python `3.13.16`, PyTorch `2.15.0+cpu`, `torch.set_num_threads(1)` (`~/venv-s1-cpu/bin/python`).
- **Frozen S1 check (`benchmarks/s1/cases.py --check`):** `S1-A1 [OK]`, `S1-A2 [OK]`, `S1-A3 [OK]`; `S1-M1`/`S1-M2` `[MISMATCH]` on AMD AVX2 per #2097 (exact output in `results.json`).
- **Total script time:** **30.186 s wall** / **25.916 s CPU** (within the 30-min cap).
- **Solve timings (`m = 100,000`, `4,041` iterations, `4,042` scan calls):**
  - Unprofiled: `8.260 s` wall / `8.248 s` CPU
  - Profiled: `8.140 s` wall / `8.135 s` CPU
  - Weight equality: `torch.equal(prof_weights, unprof_weights) == True`
- **Comparison of `(b)` against #2290 (`reports/s1-a2-lazy-a-cost/results.json`):**
  - `(b)` total here: **`1.936 s`** (`_lazy_eps_a` `0.197 s`, `torch.linalg.solve` `0.190 s`, `_lazy_eps_rho` `1.549 s`)
  - `(b)` total in #2290: **`2.144 s`** (`_lazy_eps_a` `0.210 s`, `torch.linalg.solve` `0.214 s`, `_lazy_eps_rho` `1.398 + 0.322 = 1.720 s`)
  - Difference: **-9.7 %** (within 25 %: `_lazy_eps_a` -6.1 %, `solve` -11.1 %, `_lazy_eps_rho` -9.9 %; unprofiled wall `8.26 s` vs `9.27 s` in #2290; cause not measured (the unprofiled solve has no wrappers)).

## Pre-registered Predictions (copied before results)

- **P1:** parts (c) + (e) + (f) together are ≥ 50 % of the #2290 residual-equivalent (`_lazy_a_scan` total minus (b)).
- **P2:** the median `cand.numel()` per lazy step is ≤ 1 % of m.
- **P3:** full rescans (f) take ≥ 30 % of the `_lazy_a_scan` total.

## `_lazy_a_scan` Breakdown (4,042 calls)

| Part | Seconds | % of `_lazy_a_scan` | Description |
|---|---:|---:|---|
| (a) Setup | 0.347 | 6.0% | `cholesky_inverse`, `B @ M`, two `matrix_norm` calls |
| (b) `_lazy_eps_a` + `solve` + `_lazy_eps_rho` | 1.936 | 33.2% | `0.197` + `0.190` + `1.549` s (#2290 check: `2.144 s`, -9.7%) |
| (c) `W0` `solve_triangular` | 0.071 | 1.2% | `W0` `solve_triangular` on `F[idx0]` only (the `F[idx0]` gather is in Other) |
| (d) Filter + merge + gather | 1.887 | 32.4% | 11-row `W0` score, O(m) filter mask, `nonzero`, `idx.numel()` check, `unique(cat)`, `F[cand]` gather |
| (e) `Wc` `solve_triangular` + score + `keys[cand]=` | 0.557 | 9.6% | lazy candidate solve, score, key update |
| (f) Full rescans | 0.037 | 0.6% | all-`F` `solve_triangular` + score (2 calls) |
| Other / overhead | 0.990 | 17.0% | `idx0` build, `F[idx0]` gather, margin arithmetic, `searchsorted`, argmax/argmin, wrapper gaps |
| **Total `_lazy_a_scan`** | **5.826** | **100.0%** | residual-equivalent (`total - b`) = `3.890 s` |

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

- **P1:** **MISS** — `(c + e + f) / (scan_total - b) = (0.071 + 0.557 + 0.037) / 3.890 = 0.1710` (`17.1% < 50%`).
- **P2:** **HIT** — `median(cand.numel()) / m = 47.0 / 100,000 = 0.00047` (`0.047% <= 1%`).
- **P3:** **MISS** — `f / scan_total = 0.037 / 5.826 = 0.0064` (`0.64% < 30%`).

## Next change to try

The single largest part inside `_lazy_a_scan` is **`(b)` (`_lazy_eps_a` + `solve` + `_lazy_eps_rho`: `1.936 s`, 33.2%, dominated by `_lazy_eps_rho` at `1.549 s`, 26.6%)** — this certification cost is **not** paid in full by the uncertified run. The runner-up (and the single largest part **paid by the uncertified scan too**) is **`(d)` the candidate filter (`1.887 s`, 32.4%**: 11-row `W0` score, O(m) filter mask, `nonzero`, `idx.numel()` check, `unique(cat)`, `F[cand]` gather), followed by `(e)` `Wc` (`0.557 s`, 9.6%) and `(c)` `W0` `solve_triangular` (`0.071 s`, 1.2%).
