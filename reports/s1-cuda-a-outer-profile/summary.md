# S1-M2 CUDA A Outer-Loop Phase Profile + #2238 CUDA Test Re-Run (#2259)

- **Library SHA:** `ff3086a511aa6f5c34f751249b790d3da8172633` (`origin/main`, includes PR #2262 / #2254 merge `40101124`)
- **GPU / Driver:** Tesla T4, NVIDIA driver `580.82.07`
- **OS / Python / PyTorch / CUDA:** `Linux-6.6.159+-x86_64-with-glibc2.39` / `3.13.18` / `2.14.1+cu130` / CUDA `13.0` (`torch.set_num_threads(1)`, same VM for CPU)
- **Compute units:** `0.06 CU` this task (`349.37 -> 349.31 CU`; December ≈ `151.86` of `200`, target ≥ `150` met, hard stop `185`); **0 active assignments** confirmed after `colab stop`.
- **Frozen S1 input check:** `benchmarks/s1/cases.py --check` printed `Verified 5 frozen S1 inputs.` (`S1-M2` shape `(60, 1000001, 2)`, SHA-256 `ac8c18711be6607188b509b2845d95a3a196d9f685f8009b4a4210ee3d7166f6`).
- **Artifact integrity:** `results.json` (`6599 B`), SHA-256 `a653c743854a1a16ff37784963b367a9a40120421e99759b6ec6d75ff90861f6` (LF).

## CUDA Test Re-Run (#2238 + #2254 fix)

Command: `PYTHONPATH=src /usr/bin/python3 -m pytest tests/test_maximin_locals_warm.py tests/test_fw_initial_weights_sum.py -v` (`10 passed in 140.93s`).
*(Note: the initial `run.py` invocation omitted `PYTHONPATH=src` and failed collection; `run.py` was fixed and the test command was run on a fresh T4 session `s2259t` at the same commit/runtime.)*

| Test | Verdict |
|---|---|
| `tests/test_maximin_locals_warm.py::test_maximin_locals_cpu_matches_cold_oracle[D]` | PASS |
| `tests/test_maximin_locals_warm.py::test_maximin_locals_cpu_matches_cold_oracle[A]` | PASS |
| `tests/test_maximin_locals_warm.py::test_maximin_locals_cuda_a_runs_on_cpu_and_returns_cuda` | PASS |
| `tests/test_fw_initial_weights_sum.py::test_unnormalised_warm_start_returns_unit_sum_weights[pairwise-D]` | PASS |
| `tests/test_fw_initial_weights_sum.py::test_unnormalised_warm_start_returns_unit_sum_weights[pairwise-A]` | PASS |
| `tests/test_fw_initial_weights_sum.py::test_unnormalised_warm_start_returns_unit_sum_weights[pairwise-I]` | PASS |
| `tests/test_fw_initial_weights_sum.py::test_unnormalised_warm_start_returns_unit_sum_weights[away-D]` | PASS |
| `tests/test_fw_initial_weights_sum.py::test_unnormalised_warm_start_returns_unit_sum_weights[away-A]` | PASS |
| `tests/test_fw_initial_weights_sum.py::test_unnormalised_warm_start_returns_unit_sum_weights[away-I]` | PASS |
| `tests/test_fw_initial_weights_sum.py::test_normalised_warm_start_is_bit_identical` | PASS |

## Phase Timing Table (`maximin_design(F, "A", method="interior", screen=True)`)

Measured on frozen `S1-M2` with `time.perf_counter()` + `torch.cuda.synchronize()` around each monkeypatched phase after one untimed CUDA warm-up. `% outer` is share of `(wall - _maximin_locals)`.

| Phase | CUDA A incl (s) | CUDA A calls | CUDA A % outer | CPU A incl (s) | CPU A calls | CPU A % outer |
|---|---:|---:|---:|---:|---:|---:|
| **Total wall** | **71.036** | 1 | — | **75.942** | 1 | — |
| `_maximin_locals` | 46.084 | 1 | — | 44.786 | 1 | — |
| **`wall - _maximin_locals`** | **24.952** | — | **100.0%** | **31.156** | — | **100.0%** |
| `_maximin_active_set` | 24.952 | 1 | 100.0% | 31.156 | 1 | 100.0% |
| `solve_sub` (CPU `_maximin_interior` + transfer) | **16.160** | 3 | **64.8%** | **16.230** | 3 | **52.1%** |
| `_maximin_evaluate` (outer, full/lazy cert) | **3.360** | 5 | **13.5%** | **6.112** | 5 | **19.6%** |
| `_maximin_ratio_certified_a` | **4.837** | 1 | **19.4%** | **6.890** | 1 | **22.1%** |
| `_maximin_lazy_upper` | 0.422 | 2 | 1.7% | 0.205 | 2 | 0.7% |
| `_maximin_screen_a` | 0.017 | 2 | 0.1% | 0.724 | 2 | 2.3% |
| `_score_envelope` | 0.005 | 3 | 0.0% | 0.003 | 3 | 0.0% |
| Other outer overhead | 0.150 | — | 0.6% | 0.991 | — | 3.2% |

Note: `cert_eval_sub` (`_maximin_evaluate` calls inside `solve_sub`) is `0` calls in both runs because `solve_sub` runs `ip_mod._maximin_evaluate` via `mm_mod._maximin_interior`'s module import binding (so `solve_sub` and outer `_maximin_evaluate` do not double-count).

### Solver Metadata

| Field | CUDA A | CPU A (1 thr) |
|---|---:|---:|
| `reason` | `certified` | `certified` |
| `iterations` | 181 | 181 |
| `ratio_bound` | `0.9999994675791818` | `0.9999994675791818` |
| `ratio_bound_certified` | `0.9999994674663414` | `0.9999994674663425` |
| `worst_efficiency_lower` | `0.6078174925785198` | `0.6078174925785196` |
| `screened` | 0 | 0 |
| `lazy_evals` | `[1000001, 63315, 40475]` | `[1000001, 63315, 40475]` |

## Pre-Registered Prediction (H1)

- **H1:** on CUDA, `solve_sub` plus the outer certificate evaluations account for ≥ 60% of `(wall - locals)`.
- **Result:** `(16.160 + 3.360) / 24.952 = 19.520 / 24.952 = 78.2%` → **HIT**.

## Next Change to Try

1. **`solve_sub` (`16.160 s`, 64.8% of CUDA outer time, 22.8% of total CUDA wall):** because all 3 active-set sub-solves run on CPU (`maximin.py:197`), CUDA and CPU spend essentially the exact same time (`16.160 s` vs `16.230 s`). Next change to try: warm-start or accelerate `_maximin_interior` on the active set (e.g., initialize round `r > 0` from the previous round's `(ws, lam)` or allow the sub-solve to run with multi-threaded CPU / GPU Hessian assembly) to cut the 181 total iterations / 16.2 s bottleneck.
2. **`_maximin_ratio_certified_a` (`4.837 s`, 19.4% of CUDA outer time):** single final certified pass over all `m = 1,000,001` candidates is now slower than all 5 lazy/full `_maximin_evaluate` calls combined (`3.360 s`); worth checking if it can reuse or vectorize the final enclosure scan on GPU without changing the outward-rounded certified bound.
