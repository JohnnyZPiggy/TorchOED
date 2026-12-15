# P11 Same-Host CUDA Profile — Remaining Rows (#1705)

- **Library SHA:** `33a18a8be7969aea0e628a75183a8a31c334b929`
- **Artifacts SHA-256 (`results.json`, verified before `colab stop`):** `5d9dbad491c5d9a4d73e347e2e418cc51f5698ae9478f20aba11542d358eba76`
- **Hardware & versions:** Tesla T4 (`15360 MiB`, driver `580.82.07`; L4 unavailable at allocation), Python `3.13.18`, PyTorch `2.14.1+cu130`, CUDA `13.0`, CPU `x86_64` (2 vCPUs, 1 PyTorch thread).
- **Compute units:** Start `157.91` CU -> post-stop `156.86` CU (`1.05` CU task; December ≈ `144.45` CU, well below `185` CU hard stop); `Active assignments: 0`, `Usage rate: 0.00/hr` confirmed after `colab stop`.
- **Method:** Per-row subprocesses (`reports/p11-profile-cuda-2/profile_cuda.py`), `torch.cuda.synchronize()` around every timed region, `torch.cuda.max_memory_allocated()`, `ru_maxrss` peak RSS telemetry, bounded 20–30 iter `torch.profiler` trace (`record_shapes=False`), 150 s per-device cap.

## Float32 vs Float64 D Search (`gram="float32"` vs `"float64"`, same-host)

| Path | CUDA f32 (s) | CUDA f64 (s) | CUDA f64/f32 | CPU f32 (s) | CPU f64 (s) | CPU f64/f32 | Peak CUDA bytes (f32 / f64) | Verified eff. |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `f32:D:multiplicative:100000` | 10.721 | 10.074 | 0.940× | 39.266 | 36.688 | 0.934× | 4.50e7 / 3.49e7 | 0.999991 |
| `f32:D:away:100000` | 5.639 | 3.481 | 0.617× | 11.180 | 6.328 | 0.566× | 4.21e7 / 4.21e7 | 0.999999 |
| `f32:D:multiplicative:1000000` | NOT_RUN (>150s) | 92.474 | — | NOT_RUN | NOT_RUN | — | — / 2.73e8 | 0.999982 |
| `f32:D:away:1000000` | 17.788 | 11.571 | 0.650× | 110.721 | 85.825 | 0.775× | 3.45e8 / 3.45e8 | 0.999996 |

Key finding: **away-step float32 D (#1801) is slower than float64 on CUDA T4 too** (`0.617×` at `10^5`, `0.650×` at `10^6`), and `gram="float32"` multiplicative D is also slower than float64 (`0.940×` at `10^5`, >150 s at `10^6`) because `_gram_float32` splits into 4096-row chunks (hundreds of tiny kernel launches per iteration) and runs per-iteration certificate solves.

## Remaining Paths — Same-Host Timings

| Path | Shape | CUDA (s / state) | CPU (s / state) | CPU/CUDA | Peak CUDA bytes | Peak RSS (CUDA) |
|---|---|---:|---:|---:|---:|---:|
| `approximate:A:multiplicative:1000000` | 1000000 × 10 | 114.099 | NOT_RUN (>150s) | — | 3.61e8 | 9.69e8 |
| `approximate:A:away:1000000` | 1000000 × 10 | 25.875 | NOT_RUN (>150s) | — | 5.29e8 | 1.04e9 |
| `approximate:A:mirror:1000000` | 1000000 × 10 | NOT_RUN (>150s) | NOT_RUN (>150s) | — | — | — |
| `approximate:A:pdhg:1000000` | 1000000 × 10 | NOT_RUN (>150s) | NOT_RUN (>150s) | — | — | — |
| `maximin:interior:200:1000:2` | 200 × 1000 × 2 | 7.897 | 5.180 | 0.656× | 6.66e7 | 1.15e9 |
| `maximin:interior:200:4000:2` | 200 × 4000 × 2 | FAIL (budget) | FAIL (budget) | — | — | 1.07e9 |
| `maximin:fw:200:1000:2` | 200 × 1000 × 2 | NOT_RUN (>150s) | NOT_RUN (>150s) | — | — | — |
| `maximin:fw:8:2000:6` | 8 × 2000 × 6 | 66.042 | 29.521 | 0.447× | 1.06e7 | 1.20e9 |
| `exchange` | 6561 × 15 | 55.703 | 41.900 | 0.752× | 1.41e7 | 1.22e9 |
| `sensor` | 2000 × 500 | 15.125 | 75.013 | 4.959× | 2.01e8 | 1.02e9 |
| `subset` | 100000 × 32 | 4.452 | 28.773 | 6.463× | 4.37e8 | 1.06e9 |

Note: `maximin:interior:200:4000:2` failed on both CUDA and CPU with `ValueError: output exceeds element budget/int64 limit`.

## Measured Hotspots (CUDA)

| Path | Gram | Factor/solve | Reduction | Top-k | Projection | Other | Syncs/iter |
|---|---:|---:|---:|---:|---:|---:|---:|
| `approximate:A:multiplicative:1000000` | 75.89% | 12.95% | 2.23% | 0.00% | 0.00% | 8.93% | 4.533 |
| `approximate:A:away:1000000` | 64.70% | 3.36% | 6.35% | 0.00% | 0.12% | 25.47% | 20.200 |
| `sensor` | 76.94% | 14.36% | 0.98% | 0.00% | 0.00% | 7.73% | 25.884 |
| `subset` | 49.36% | 31.84% | 6.17% | 0.00% | 0.00% | 12.63% | 9.356 |

(`maximin:interior:200:1000:2`, `maximin:fw:8:2000:6`, and `exchange` profiler passes exceeded the 120 s trace cap and are recorded as `NOT_RUN` in `results.json`; top-10 CUDA kernels per profiled path are stored in `results.json`.)

## Timed `torch.compile` Comparisons

- `compile:D:pdhg:100000`: `NOT_COMPARABLE` (`RecursionError: maximum recursion depth exceeded` while Dynamo traces the full Python solver loop).
- `compile:A:pdhg:100000`: `NOT_COMPARABLE` (`RecursionError: maximum recursion depth exceeded` while Dynamo traces the full Python solver loop).

## Next Change to Try

1. In `_gram_float32` (CUDA path), increase the chunk size (e.g. `65536` or full-matrix single GEMM on GPU) and hoist the `F.float()` cast once outside the iteration loop; current 4096-row chunking and per-iteration `F.float()` copies make `gram="float32"` slower than float64 on T4 for both multiplicative and away-step D.
2. Wrap only the inner per-iteration tensor kernel (not the full Python convergence loop) when evaluating `torch.compile` on PDHG.
