# S1-M2 CUDA A with CPU Local Solves — GPU Benchmark Report (#2241)

- **Environment:** Google Colab Standard VM, `Tesla T4` (15360 MiB, driver `580.82.07`), `Linux-6.6.159+-x86_64-with-glibc2.39`, Python `3.13.18`, torch `2.14.1+cu130`, CUDA `13.0`.
- **Base SHA (`main`):** `dfd9cff696f01554a20f808d4396b6c916fea50f`
- **Head SHA (PR #2247 / #2238):** `f0f5e993776d54bc044670d59d245e1e0628c033`
- **Frozen S1 input check:** `Verified 5 frozen S1 inputs.` (`S1-M2`: shape `(60, 1000001, 2)`, sha256 `ac8c18711be6607188b509b2845d95a3a196d9f685f8009b4a4210ee3d7166f6`).
- **Compute units:** `0.22 CU` (`349.59 → 349.37`), active assignments at end: `0`.
- **Artifact SHA-256 (`results.json`, LF):** `0b57a39f21044b42d05ce04ee0129c89534fc49672ca93e5e2133348bdc0244b`

## Results (`maximin_design(F, crit, method="interior", screen=True)`, 1 untimed warm-up)

| Run | SHA | Wall (s) | `_maximin_locals` (s) | Iterations | `ratio_bound` | `ratio_bound_certified` | `reason` |
|---|---|---:|---:|---:|---:|---:|---|
| CUDA A, base | `dfd9cff6` | 86.540 | 60.020 | 172 | 0.999999529579 | 0.999999529466 | `certified` |
| CUDA A, head | `f0f5e993` | 74.172 | 48.677 | 181 | 0.999999467579 | 0.999999467466 | `certified` |
| CUDA D, head | `f0f5e993` | 17.328 | 2.800 | 121 | 0.999999711891 | 0.999999711795 | `certified` |
| CPU A (1 thread), head | `f0f5e993` | 82.230 | 47.291 | 181 | 0.999999467579 | 0.999999467466 | `certified` |

## Pre-registered predictions

- **G1** (`CUDA A head` wall ≤ `0.85 × CUDA A base` wall): **MISS** (`74.172 / 86.540 = 0.857081×`, `0.007` above threshold).
- **G2** (`CUDA A head` wall ≤ `CPU A head` wall on the same VM): **HIT** (`74.172 / 82.230 = 0.902007×`).

## #2238 CUDA test on GPU

- Command: `PYTHONPATH=src pytest tests/test_maximin_locals_warm.py -v`
- Result: **FAIL** (`1 failed, 2 passed in 52.92s`).
- Failing test: `test_maximin_locals_cuda_a_runs_on_cpu_and_returns_cuda` raised `ValueError: weights must sum to 1` inside `torchoed/operators/information.py:91` (called from `torchoed/solvers/maximin.py:87` on the CPU reference solve `F_cpu`, line 42 of the test). Note: this test was skipped on CPU-only CI runners.

## Next change to try

1. Fix the weight-sum drift in `test_maximin_locals_cuda_a_runs_on_cpu_and_returns_cuda` (or renormalize weights returned by `approximate_design` for Criterion A after many iterations, matching the away-step fix for #2146).
2. With `_maximin_locals` now down from `60.0 s` to `48.7 s` (matching CPU A's `47.3 s`), the remaining `25.5 s` in CUDA A is in the outer active-set / screening loop (`ratio_bound` takes `181` vs `172` iterations); profiling the post-#2238 active-set loop or parallelizing the 60 CPU A local solves across VM vCPUs is the next lever to cut CUDA A below `0.85×` base.
