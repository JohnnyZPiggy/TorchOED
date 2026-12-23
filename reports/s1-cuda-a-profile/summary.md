# S1-M2 CUDA vs CPU Maximin A/D Profile (#2211)

- **Library SHA:** `477172fad8ef70c3f53aae236276363b9777600f` (`origin/main`)
- **GPU / Driver:** Tesla T4 (15,360 MiB), NVIDIA driver `580.82.07`
- **OS / Python / PyTorch / CUDA:** `Linux-6.6.159+-x86_64-with-glibc2.39` / `3.13.18` / `2.14.1+cu130` / CUDA `13.0` (`torch.set_num_threads(1)`, same VM for CPU)
- **Compute units:** `0.40 CU` this task (`349.99 -> 349.59 CU`; December target ≥ 150 met, hard stop 185); **0 active assignments** confirmed after `colab stop`.
- **Frozen S1 input check:** `benchmarks/s1/cases.py --check` printed `Verified 5 frozen S1 inputs.` (`S1-M2` SHA-256 `ac8c18711be6607188b509b2845d95a3a196d9f685f8009b4a4210ee3d7166f6`).
- **Artifact integrity:** `results.json` (`15281 B`), SHA-256 `0df2c9c0c5621fd6d875540aa25f9f87ade6ef6827257a125e229db6914c9141` (LF).

## Dominant Cost

The dominant cost of CUDA A on S1-M2 is the 60 sequential local `approximate_design` solves (`59.428 s`, **71.6%** of the `83.026 s` wall time), which are **76.8×** slower than CUDA D local solves (`0.774 s`) and **15.020 s** slower than 1-thread CPU A local solves (`44.408 s`) on the same VM, driven by double-precision `addmv_`/`mm` scans and per-iteration `cudaStreamSynchronize` stalls (`aten::_local_scalar_dense`, `aten::nonzero`).

## Phase Timing Table (`method="interior"`, `screen=True`, same T4 VM)

Timings use `time.perf_counter()` with `torch.cuda.synchronize()` around wrapped calls in `run.py` only. `excl` subtracts wrapped child calls; `incl` is total wrapped wall time.

| Run | Wall (s) | `ratio_bound` | `local_solves` excl (60 calls) | `maximin_interior` excl / incl | `maximin_evaluate` (calls) | `screening` | `lazy_upper_bound` | Unattributed (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **CUDA A** | **83.026** | 0.999999530 | **59.428 s (71.6%)** | 10.882 / 17.932 s (3) | 10.119 s (180) | 0.016 s (2) | 0.310 s (5) | 2.269 |
| **CUDA D** | **17.636** | 0.999999712 | **0.774 s (4.4%)** | 1.909 / 6.478 s (4) | 7.550 s (132) | 0.035 s (3) | 0.303 s (7) | 7.065 |
| **CPU A (1 thr)** | **70.585** | 0.999999468 | **44.408 s (62.9%)** | 9.340 / 16.361 s (3) | 12.972 s (189) | 0.439 s (2) | 0.232 s (5) | 3.194 |

Container totals:
- **CUDA A:** `_maximin_locals` = `61.571 s` (74.2%), `_maximin_active_set` = `21.455 s` (25.8%). `lazy_evals = [1000001, 63563, 40247]`.
- **CUDA D:** `_maximin_locals` = `2.869 s` (16.3%), `_maximin_active_set` = `14.767 s` (83.7%). `lazy_evals = [1000001, 130404, 160432, 146437]`.
- **CPU A:** `_maximin_locals` = `46.808 s` (66.3%), `_maximin_active_set` = `23.777 s` (33.7%). `lazy_evals = [1000001, 63315, 40475]`.

Note: on CUDA, active-set sub-solves (`_maximin_interior`) run on CPU (`maximin.py:195`), so `maximin_evaluate` includes both the CPU sub-solve evaluations (`~7.05 s` in CUDA A, `~4.57 s` in CUDA D) and the outer full-set/lazy GPU evaluations (`~3.07 s` in CUDA A, `~2.98 s` in CUDA D).

## `torch.profiler` Top Ops (CUDA A)

> Full-run 60-scenario `torch.profiler(activities=[CPU, CUDA], record_shapes=False)` OOM-killed twice (`EXIT_CODE=-9`) on the 12 GB Colab standard VM (0 swap), including when flushed per top-level call due to Kineto/CUPTI buffer growth. Below is the complete representative single-scenario capture for `approximate_design(F_cuda[0], "A", tol=1e-9, max_iter=100_000)` (`wall_s = 0.094 s`, `iterations = 1`, `efficiency_bound = 1.000000000000`). Full 15-row tables are in `results.json`.

### Top 15 Self CUDA Time (`local_solve` `F_cuda[0]`)

| # | Op / Kernel | Calls | Self CUDA (ms) | Self CPU (ms) |
|---:|---|---:|---:|---:|
| 1 | `aten::addmv_` | 10 | 32.959 | 0.214 |
| 2 | `gemv2T_kernel_val<..., double, ...>` | 8 | 32.951 | 0.000 |
| 3 | `aten::mm` | 8 | 31.238 | 0.226 |
| 4 | `volta_dgemm_64x64_tt` | 2 | 15.587 | 0.000 |
| 5 | `volta_dgemm_64x64_tn` | 2 | 15.587 | 0.000 |
| 6 | `aten::linalg_solve_triangular` | 4 | 5.037 | 0.115 |
| 7 | `batch_trsm_right_kernel<double, ...>` | 2 | 5.022 | 0.000 |
| 8 | `aten::sum` | 10 | 1.350 | 0.186 |
| 9 | `reduce_kernel<512, 1, ...>` | 10 | 1.350 | 0.000 |
| 10 | `aten::mul` | 46 | 1.264 | 0.511 |
| 11 | `vectorized_elementwise_kernel<2, CUDAFunctor_add<double>, ...>` | 18 | 1.216 | 0.000 |
| 12 | `aten::pow` | 14 | 1.099 | 0.242 |
| 13 | `pow_tensor_scalar_kernel_impl<double, double>` | 13 | 1.097 | 0.000 |
| 14 | `aten::sub` | 16 | 1.018 | 0.181 |
| 15 | `elementwise_kernel<..., MulFunctor<double>>` | 16 | 0.970 | 0.000 |

### Top 15 Self CPU Time (`local_solve` `F_cuda[0]`)

| # | Op | Calls | Self CPU (ms) | CPU Total (ms) | Self CUDA (ms) |
|---:|---|---:|---:|---:|---:|
| 1 | `cudaStreamSynchronize` | 34 | 71.973 | 71.973 | 0.000 |
| 2 | `Activity Buffer Request` | 1 | 2.409 | 2.409 | 0.000 |
| 3 | `cudaLaunchKernel` | 259 | 2.044 | 2.044 | 0.000 |
| 4 | `aten::mul` | 46 | 0.511 | 0.866 | 1.264 |
| 5 | `cudaMemcpyAsync` | 49 | 0.485 | 0.485 | 0.000 |
| 6 | `aten::empty` | 55 | 0.288 | 0.288 | 0.000 |
| 7 | `aten::pow` | 14 | 0.242 | 0.368 | 1.099 |
| 8 | `aten::_local_scalar_dense` | 30 | 0.238 | 61.047 | 0.049 |
| 9 | `aten::mm` | 8 | 0.226 | 0.291 | 31.238 |
| 10 | `aten::addmv_` | 10 | 0.214 | 0.292 | 32.959 |
| 11 | `aten::copy_` | 34 | 0.213 | 0.539 | 0.561 |
| 12 | `aten::nonzero` | 3 | 0.189 | 11.772 | 0.126 |
| 13 | `aten::sum` | 10 | 0.186 | 0.270 | 1.350 |
| 14 | `aten::sub` | 16 | 0.181 | 0.280 | 1.018 |
| 15 | `aten::cholesky_inverse` | 4 | 0.126 | 1.088 | 0.040 |

## Next Change to Try

Since `_maximin_active_set` on CUDA A is already faster than CPU A (`21.455 s` vs `23.777 s`) and **71.6%** of CUDA A time is inside the 60 sequential local `approximate_design` calls (`59.428 s` CUDA vs `44.408 s` CPU with warm start), the highest-leverage next `src` change is to run A's `_maximin_locals` warm-started on CPU (immediately saving ~15 s on S1-M2) **or** reduce full-set double-precision `addmv_`/`mm` scans and `aten::_local_scalar_dense` syncs inside `approximate_design(..., "A")` (e.g. certified lazy A scan without the loose-`‖X‖₂` slowdown tracked in `#2212`).
