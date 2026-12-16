# P11 / P5 GPU Benchmark: Float32 Cast-Once D/A Search on CUDA at 1e5/1e6, tol=1e-6 (#1969)

- **Library SHA:** `f5eb23ea0200b697137eb4348dc4d4e7ce6f52e5` (`main` at CLAIM time)
- **Artifacts SHA-256 (`results.json`, verified before `colab stop`):** `4fb156bdb3ecfd53b67c57476715a14f98e3e0eeb53591af88e0c8dcb0dca3c3`
- **Hardware & versions:** Tesla T4 (`15360 MiB`, driver `580.82.07`), Python `3.13.18`, PyTorch `2.14.1+cu130`, CUDA `13.0`, CPU `x86_64` (2 vCPUs, 1 thread for CPU rows), seed `0`, `p = 10`, `tol = 1e-6`, `max_iter = 100000`.
- **Compute units:** Start `155.51` CU -> post-stop `154.69` CU (`0.82` CU task, budget <= 10 CU; December ≈ `146.51` CU, hard stop `185` CU); `Active assignments: 0`, `Usage rate: 0.00/hr` confirmed after `colab stop`.
- **Method:** One subprocess per row (`reports/p11-cuda-float32-cast/run.py`), `torch.cuda.synchronize()` around every timed `approximate_design` call, float64 efficiency certificate computed on returned weights, VRAM reported in MiB (`bytes / 2^20`), PASS requires `iterations < max_iter` and `float64_cert >= 1 - tol`.

## Row Results (16 CUDA + 2 Same-Host CPU)

| Row ID | Status | Wall (s) | Iters | Float64 Eff. | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---:|
| `cuda:D:multiplicative:f64:1e5` | PASS | 105.41 | 21711 | 0.9999990 | 33.31 |
| `cuda:D:multiplicative:f32:1e5` | PASS | 105.46 | 21711 | 0.9999990 | 34.50 |
| `cuda:D:away:f64:1e5` | PASS | 4.76 | 2307 | 0.9999990 | 40.17 |
| `cuda:D:away:f32:1e5` | PASS | 6.14 | 2307 | 0.9999990 | 44.91 |
| `cuda:A:multiplicative:f64:1e5` | PASS | 77.83 | 13040 | 0.9999990 | 41.70 |
| `cuda:A:multiplicative:f32:1e5` | PASS | 77.82 | 13040 | 0.9999990 | 42.89 |
| `cuda:A:away:f64:1e5` | PASS | 17.38 | 7130 | 0.9999991 | 57.73 |
| `cuda:A:away:f32:1e5` | NOT_RUN | 0.04 | — | — | — |
| `cuda:D:multiplicative:f64:1e6` | PASS | 199.49 | 4395 | 0.9999990 | 259.90 |
| `cuda:D:multiplicative:f32:1e6` | PASS | 174.94 | 4395 | 0.9999990 | 267.96 |
| `cuda:D:away:f64:1e6` | PASS | 11.23 | 1960 | 0.9999990 | 328.56 |
| `cuda:D:away:f32:1e6` | PASS | 22.36 | 1960 | 0.9999990 | 366.71 |
| `cuda:A:multiplicative:f64:1e6` | PASS | 332.95 | 5830 | 0.9999990 | 343.82 |
| `cuda:A:multiplicative:f32:1e6` | PASS | 326.51 | 5830 | 0.9999990 | 351.88 |
| `cuda:A:away:f64:1e6` | PASS | 51.53 | 4212 | 0.9999990 | 504.05 |
| `cuda:A:away:f32:1e6` | NOT_RUN | 0.05 | — | — | — |
| `cpu:D:multiplicative:f64:1e5` | NOT_RUN | 300.25 | — | — | — |
| `cpu:D:multiplicative:f32:1e5` | NOT_RUN | 300.24 | — | — | — |

Notes: `cuda:A:away:f32:{1e5,1e6}` raised `ValueError` because `gram="float32"` is unsupported for `away A` in `src/torchoed/solvers/approximate.py`. Both same-host CPU `D:multiplicative:1e5` rows hit the 300 s cap at `tol = 1e-6` (21,711 iterations required on CUDA).

## Float32 / Float64 Time Ratios (CUDA T4, tol = 1e-6)

| `(C, M, m)` | f32 (s) | f64 (s) | `f32 / f64` | `f64 / f32` speedup | #1942 `f64 / f32` |
|---|---:|---:|---:|---:|---:|
| `(D, multiplicative, 1e5)` | 105.46 | 105.41 | 1.000× | 1.000× | 0.940× |
| `(D, away, 1e5)` | 6.14 | 4.76 | 1.290× | 0.775× | 0.617× |
| `(A, multiplicative, 1e5)` | 77.82 | 77.83 | 1.000× | 1.000× | — |
| `(D, multiplicative, 1e6)` | 174.94 | 199.49 | 0.877× | 1.140× | NOT_RUN (>150 s) |
| `(D, away, 1e6)` | 22.36 | 11.23 | 1.991× | 0.502× | 0.650× |
| `(A, multiplicative, 1e6)` | 326.51 | 332.95 | 0.981× | 1.020× | — |

## Findings & Next Change to Try

- Casting `F` once (#1968) eliminated the #1942 float32 slowdown on multiplicative D (`0.940×` -> `1.000×` at `10^5`, and `1.140×` speedup at `10^6`, `174.94 s` vs `199.49 s`), while multiplicative A is near parity (`1.000×` at `10^5`, `1.020×` at `10^6`).
- However, `away` D with `gram="float32"` remains slower than float64 on T4 (`0.775×` at `10^5`, `0.502×` at `10^6`) because `away` already uses fast rank-1 updates in float64 (`4.76 s` at `10^5`, `11.23 s` at `10^6`), and `away` float64 beats `multiplicative` float32 by `15.6×` on D and `6.3×` on A at `10^6`.
- **Next change to try:** Default GPU-scale D/A to `method="away"` in float64 rather than chasing float32 multiplicative gains; if float32 multiplicative is kept for memory-bandwidth-bound `m >= 10^6` runs, keep the full-matrix float32 loop without chunking and amortize certificate checks every `k` iterations (e.g., `k = 10` or `20`) to cut per-iteration launch and sync overhead on T4.
