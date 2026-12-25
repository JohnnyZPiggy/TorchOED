# Summary — S1-M2 CUDA maximin I windowed profile (#2357)

- **Git SHA (measured `src/`):** `8d6218b0241003936ae059003d39199d2c65ed8d` | `src/` and `tests/` equal `main` (`8d6218b0`).
- **Script commit (`run.py`):** `1f853c2` (unchanged in this commit; `git_sha` `8d6218b0` names the `src/` measured).
- **GPU / Software:** Tesla T4, 580.82.07 | CUDA 13.0 | torch 2.14.1+cu130 | Python 3.13.18
- **Colab CU:** 299.46 → 299.41 (**0.05 CU** used for task; budget ≤ 2 CU). **December CU month total:** ≈ **152.85** of 200 (source: Issue #83 had ≈ 152.8 before this task + 0.05 CU measured). **Active assignments after stop: 0.**
- **Frozen input SHA-256:** `ac8c18711be6607188b509b2845d95a3a196d9f685f8009b4a4210ee3d7166f6` (`Verified 5 frozen S1 inputs.`).
- **Timed solve:** wall = **24.919 s** | CPU = **24.732 s** | reason = `certified` | iterations = 47 | screened = 67113 | ratio_bound_certified = `0.999999056086` | worst_efficiency_lower = `0.617169842191`

## Pre-registered predictions
- **P1:** `_maximin_ratio_certified_i` called ≥ 5 times per solve → **MISS** (1 call(s): 1 in round loop, 0 at final site).
- **P2:** device-to-host sync ops ≥ 20 % of self CPU time in active window → **NOT_RUN** (profile status `NOT_RUN`; schedule changed from the specified wait=3 to wait=0 after the solve took 3 outer rounds; key_averages() held only cudaDeviceSynchronize; total self CPU = 0.009868 ms, no sync op share measured).
- **P3:** wrapped functions of (a) explain ≥ 80 % of time outside `_maximin_locals` → **MISS** (10.458 s / 14.294 s = **73.2%** exclusive; residual = 3.836 s; `_assemble_information_explicit` is nested inside `_maximin_ratio_certified_i`).

## (a) Wrapper timings (exclusive vs nested)
| Function | Calls | Total (s) | Mean (s) | Note |
|---|---:|---:|---:|---|
| `_maximin_locals` | 1 | 10.625 | 10.6254 | locals phase |
| `_maximin_interior` | 3 | 4.426 | 1.4754 | outside locals (CPU subproblem transfer + solve) |
| `_maximin_screen_i` | 2 | 0.018 | 0.0089 | outside locals |
| `_maximin_screen_lev` | 2 | 0.023 | 0.0116 | outside locals |
| `_assemble_information_explicit` | 60 | 4.290 | 0.0715 | nested inside `_maximin_ratio_certified_i` (71.6% of cert) |
| `_maximin_ratio_certified_i_round_loop` | 1 | 5.991 | 5.9907 | call site: round loop (line 222) |
| `_maximin_ratio_certified_i` | 1 | 5.991 | 5.9907 | outside locals (total) |

- Time outside `_maximin_locals`: **14.294 s** (24.919 − 10.625).
- Exclusive sum of wrapped outside-locals functions: **10.458 s (73.2%)**; unattributed residual (likely `_maximin_evaluate` full-set scans): **3.836 s (26.8%)**.

## (b) Windowed profiler output
- Status: `NOT_RUN` | Reason: schedule changed from the specified wait=3 to wait=0 after the solve took 3 outer rounds; key_averages() held only cudaDeviceSynchronize
- Wrapper: `torchoed.solvers.maximin._maximin_interior` | Schedule: `wait=0, warmup=1, active=2 (wait=3 captured 0 steps because solve took 3 outer rounds)` | Steps: 3
- Total self CPU ms: 0.009868 | Recorded top op: `cudaDeviceSynchronize` (1 call, 0.0099 ms self CPU, 0.0000 ms self device).

## Next change to try
- Attack **`_assemble_information_explicit`** inside `_maximin_ratio_certified_i`: **60 calls, 4.290 s** (71.6% of the 5.991 s certificate) because the certificate loops over K=60 scenarios sequentially over full m=10^6 rows even when `w` is sparse. Restricting/batching nonzero-weight rows should save **~3–4 s** on S1-M2 CUDA I. Secondary target: **`_maximin_interior`** (4.426 s across 3 calls, copies `Fs` to CPU).

## LF SHA-256
- `run.py`: `3848346d3650700f730d3b497ce7e346a1d5cff62bfe44ca6184108bcc84abb2`
- `results.json`: `4a73577dae2a9214b0d9c0e65b8a2a865ce319feb325adb70443a4a95e67d7f7`
