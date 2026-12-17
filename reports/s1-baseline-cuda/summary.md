# Phase S RQ3 / S1 / P5 / P11: Frozen S1 Baseline on CUDA + Float32 Scan Verdict (#2089)

## Environment & Provenance
- **GPU:** Tesla T4 (driver 580.82.07, CUDA 13.0)
- **CPU:** Intel(R) Xeon(R) CPU @ 2.00GHz (2 logical cores; 1 thread per CPU row)
- **Python / PyTorch:** 3.13.18 / 2.14.1+cu130
- **Library SHAs:** `#2087` head `91817f4c83b8c16dce95a50fc8752b06c4601b02` (contains `#2083`); base pre-`#2083` `b9dceafcf352097a0aca137a4fb15ee624715415`; frozen S1 cases `04fe94cf7da31ba4dc45ac49e0c390ad9e4a7783`
- **Compute units (CU):** 2.66 CU this task (0.42 CU initial idle-reclaimed session + 2.24 CU completed session); December month ≈ 149.66 / 200 CU (balance 151.54 CU after stop; 0 active assignments confirmed).
- **`results.json` SHA-256:** `6a374dfdb1dbed35620539f6976a497dbe09819c85eef33b079e619f2cef7d26` (verified before `colab stop`).

## Step 1: CUDA Tests (`#2087` head)
- `pytest -q tests/test_maximin_cpu_subsolve.py tests/test_maximin_float32_scan.py`: **FAIL** (7 passed, 1 failed).
- `tests/test_maximin_float32_scan.py`: **7/7 PASS** on CUDA.
- `tests/test_maximin_cpu_subsolve.py::test_maximin_cuda_cpu_subsolve_matches_cpu`: **FAIL** — both CPU and CUDA certified (`ratio_bound` 0.9999999792 vs 0.9999999659), but `|diff| = 1.329e-8 > 1e-9`.

## Table 1: Frozen S1 Baseline — CUDA vs Same-Host CPU (1 thread, 600 s cap)

| Case | Crit | Method | CUDA (s) | CUDA Status | CPU (s) | CPU Status | CUDA/CPU |
|---|---|---|---:|---|---:|---|---:|
| S1-A1 | D | pairwise | 2.887 | PASS | 1.183 | PASS | 2.44x |
| S1-A1 | D | away | 3.255 | PASS | 2.044 | PASS | 1.59x |
| S1-A1 | D | multiplicative | 4.057 | PASS | 10.690 | PASS | 0.38x |
| S1-A1 | A | pairwise | 5.492 | PASS | 3.433 | PASS | 1.60x |
| S1-A1 | A | away | 7.056 | PASS | 6.763 | PASS | 1.04x |
| S1-A1 | A | multiplicative | 4.086 | PASS | 42.133 | PASS | 0.10x |
| S1-A2 | D | pairwise | 4.377 | PASS | 6.664 | PASS | 0.66x |
| S1-A2 | D | away | 6.282 | PASS | 9.529 | PASS | 0.66x |
| S1-A2 | D | multiplicative | 35.163 | PASS | 136.199 | PASS | 0.26x |
| S1-A2 | A | pairwise | 7.866 | PASS | 37.673 | PASS | 0.21x |
| S1-A2 | A | away | 9.095 | PASS | 52.910 | PASS | 0.17x |
| S1-A2 | A | multiplicative | 117.263 | PASS | 600.145 | CAP | n/a |
| S1-A3 | D | pairwise | 11.344 | PASS | 52.529 | PASS | 0.22x |
| S1-A3 | D | away | 13.881 | PASS | 92.989 | PASS | 0.15x |
| S1-A3 | D | multiplicative | 159.490 | PASS | 600.167 | CAP | n/a |
| S1-A3 | A | pairwise | 70.402 | PASS | 600.190 | CAP | n/a |
| S1-A3 | A | away | 82.255 | PASS | 600.148 | CAP | n/a |
| S1-A3 | A | multiplicative | 600.216 | CAP | 600.141 | CAP | n/a |
| S1-M1 | D | interior | 4.928 | PASS | 7.044 | PASS | 0.70x |
| S1-M1 | A | interior | 19.892 | PASS | 14.365 | PASS | 1.38x |
| S1-M2 | D | interior | 20.219 | PASS | 48.584 | PASS | 0.42x |
| S1-M2 | A | interior | 90.796 | PASS | 139.447 | PASS | 0.65x |

## Table 2: Maximin Variants on S1-M2 (`m = 1,000,001`) with Phase Split

| Device | Crit | Variant | Wall (s) | Locals (s) | Interior (s) | Evaluate (s) | Other (s) | Iters | Reason | `ratio_bound` | `scan_candidates` |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| cuda | D | `a_base_f64` | 34.972 | 3.278 | 21.876 | 9.726 | 0.093 | 173 | certified | 0.9999996140 | - |
| cuda | D | `b_2087_f64` | 19.642 | 3.324 | 6.453 | 9.770 | 0.095 | 121 | certified | 0.9999997119 | - |
| cuda | D | `c_2087_f32` | 16.034 | 3.282 | 4.057 | 8.606 | 0.089 | 82 | certified | 0.9999997916 | [1395, 1648, 1838] |
| cuda | A | `a_base_f64` | 109.296 | 60.384 | 40.621 | 8.218 | 0.074 | 242 | certified | 0.9999994152 | - |
| cuda | A | `b_2087_f64` | 88.593 | 60.500 | 19.443 | 8.581 | 0.070 | 172 | certified | 0.9999995296 | - |
| cuda | A | `c_2087_f32` | 87.692 | 60.830 | 19.249 | 7.541 | 0.072 | 172 | certified | 0.9999995296 | [7997, 7702, 7585] |
| cpu | D | `a_base_f64` | 48.731 | 14.905 | 8.391 | 22.703 | 2.732 | 159 | certified | 0.9999997229 | - |
| cpu | D | `b_2087_f64` | 49.137 | 14.944 | 8.727 | 22.711 | 2.756 | 159 | certified | 0.9999997229 | - |
| cpu | D | `c_2087_f32` | 42.813 | 14.741 | 4.345 | 21.485 | 2.241 | 87 | certified | 0.9999997857 | [1401, 1667, 1805] |
| cpu | A | `a_base_f64` | 142.383 | 92.387 | 29.948 | 17.936 | 2.112 | 260 | certified | 0.9999991148 | - |
| cpu | A | `b_2087_f64` | 142.387 | 91.715 | 30.870 | 17.727 | 2.075 | 260 | certified | 0.9999991148 | - |
| cpu | A | `c_2087_f32` | 141.016 | 91.551 | 30.113 | 17.279 | 2.073 | 260 | certified | 0.9999991148 | [7999, 7691, 7577] |

## Float32 Verdict
At equal float64 certificate (`ratio_bound >= 1 - 1e-6`), `scan="float32"` (c) vs `scan="float64"` (b) on `S1-M2` gives a **1.23x** total wall speed-up on CUDA D (`19.642s -> 16.034s`) and **1.01x** on CUDA A (`88.593s -> 87.692s`). On same-host CPU (1 thread), the speed-up is **1.15x** on D (`49.137s -> 42.813s`) and **1.01x** on A (`142.387s -> 141.016s`). All four speed-ups are `>= 1.0x`, though modest on A because `_maximin_locals` dominates wall time (60.8 s = 69% on CUDA A), while CPU sub-solves (`#2083`, (a)->(b)) delivered **1.78x** on CUDA D and **1.23x** on CUDA A.

## Next Change to Try
Accelerate `_maximin_locals` for A-optimality on CUDA (currently 60.5 s / 69% of total `S1-M2` A wall) by batching or screening the 60 per-scenario local A solves.
