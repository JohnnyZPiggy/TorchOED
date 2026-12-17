# P3 / P5 GPU Benchmark: Active-Set Maximin on CUDA at m = 10^6 After Budget Fix (#2038)

- **Library SHA:** `bdfca93b5ba01c1359dd613524c0913a44698efc` (`#2037` / PR `#2069` head; caller-sized `max_elements` in `maximin`, `certificates/robust`, and `solvers/mirror_prox`)
- **Artifacts SHA-256 (`results.json`, verified before `colab stop`):** `020c65d805160b52e343aec15056f7248761400589585a0759884642b02730a5`
- **Hardware & versions:** Tesla T4 (`14912.69 MiB` usable / `15360 MiB` total, driver `580.82.07`), Python `3.13.18`, PyTorch `2.14.1+cu130`, CUDA `13.0`, CPU `x86_64` (2 vCPUs, 1 thread for CPU rows), `tol = 1e-6`, cap `1800 s` per `m = 10^6` row (`600 s` for `m = 10^5` reference).
- **Compute units:** Start `154.58` CU -> post-stop `154.29` CU (`0.29` CU task, budget <= 10 CU; December ~`146.91` CU, hard stop `185` CU); `Active assignments: 0`, `Usage rate: 0.00/hr` confirmed after `colab stop`.
- **Method:** One subprocess per row (`reports/p3-maximin-million-cuda/run.py`), `torch.cuda.synchronize()` around every timed `maximin_design(..., method="interior", tol=1e-6)` call, peak VRAM via `torch.cuda.max_memory_allocated() / 2^20`, peak RSS via `resource.getrusage(RUSAGE_SELF).ru_maxrss * 1024`, float64 `maximin_certificate` re-check on all candidates on GPU for all `m = 1 000 001` rows (and on CPU for the `m = 100 001` reference).

## Row Results (3 CUDA + 2 Same-Host CPU)

| Row ID | Status | Wall (s) | Iters | Reason | Ratio Bound | Worst Eff. Lower | Support (>1e-9) | Peak VRAM (MiB) | Peak RSS (MiB) | Recheck \|Δratio\| |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `cuda:exp_decay:D:m1000001` | PASS | 34.64 | 173 | certified | 0.9999996 | 0.7875406 | 638 | 3254.57 | 2355.63 | 0.0e+00 (GPU) |
| `cuda:exp_decay:A:m1000001` | PASS | 109.06 | 242 | certified | 0.9999994 | 0.6078175 | 413 | 3273.82 | 2355.95 | 0.0e+00 (GPU) |
| `cpu1t:exp_decay:D:m1000001` | PASS | 47.76 | 159 | certified | 0.9999997 | 0.7875406 | 646 | 0.00 | 4056.63 | 2.2e-16 (GPU) |
| `cpu1t:exp_decay:A:m1000001` | PASS | 136.54 | 260 | certified | 0.9999991 | 0.6078175 | 500 | 0.00 | 4653.28 | 2.4e-13 (GPU) |
| `cuda:exp_decay:D:m100001` | PASS | 10.36 | 65 | certified | 0.9999999 | 0.7875406 | 310 | 333.76 | 1453.74 | 6.7e-16 (CPU) |

Notes:
- All four `m = 1 000 001` rows (`K = 60`, `p = 2`) certified cleanly to `ratio_bound >= 1 - 1e-6`, with full-candidate GPU float64 `maximin_certificate` re-checks agreeing to `<= 2.4e-13` (exact `0.0` on both CUDA rows).
- Same-session reference `cuda:exp_decay:D:m100001` matched `#2003` (`10.36 s` vs `10.21 s`, `65` iters, `310` support, `333.76 MiB` peak VRAM, `ratio_bound = 0.9999999`, CPU re-check `6.7e-16`).

## CUDA / CPU Wall-Time Ratio at m = 1 000 001 (Same-Host, 1 CPU Thread)

| Criterion | CUDA T4 (s) | CPU 1t (s) | CUDA / CPU | CPU / CUDA speedup |
|---|---:|---:|---:|---:|
| D | 34.64 | 47.76 | 0.725× | 1.379× |
| A | 109.06 | 136.54 | 0.799× | 1.252× |

## Findings & Next Change to Try

- With the `#2037` element-budget fix, active-set maximin certifies both D and A at `m = 1 000 001` (`K = 60`, `p = 2`) on a single Tesla T4 in `34.64 s` (D) and `109.06 s` (A), using `3.25–3.27 GiB` peak VRAM (~22% of T4 memory) and `~2.36 GiB` host RSS.
- Unlike `m = 100 001` in `#2003` (where T4 was `1.81×` slower than 1-thread CPU for D and `1.63×` slower for A), at `m = 1 000 001` the full-candidate `m`-vector certificate scans dominate enough that T4 pulls ahead of 1-thread CPU on both criteria (`0.725×` CUDA/CPU = `1.38×` speedup for D; `0.799×` CUDA/CPU = `1.25×` speedup for A).
- **Next change to try:** Batch `_maximin_locals` across the `K` scenarios and keep small active-set (`|S| <= 1000`) inner interior-point Newton solves on CPU (sending only the full-candidate `m`-vector certificate scans to CUDA), which should turn the `1.25–1.38×` speedup at `m = 10^6` into a much larger GPU win while preserving exact float64 certification.
