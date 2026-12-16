# P3 / P5 GPU Benchmark: Active-Set Maximin on CUDA at m = 10^5 and 10^6 (#2003)

- **Library SHA:** `4c9fb316e2f17324cc667d2a78c3aa0d19643199` (`main` at CLAIM time; contains #1978 `1079256c`)
- **Artifacts SHA-256 (`results.json`, verified before `colab stop`):** `3237b09574f7e408c10ad23b57ba9de73807c9eaf4baa970134a2e844ae3ff90`
- **Hardware & versions:** Tesla T4 (`14912.69 MiB` usable / `15360 MiB` total, driver `580.82.07`), Python `3.13.18`, PyTorch `2.14.1+cu130`, CUDA `13.0`, CPU `x86_64` (2 vCPUs, 1 thread for CPU rows), `tol = 1e-6`, cap `1800 s` per row.
- **Compute units:** Start `154.69` CU -> post-stop `154.58` CU (`0.11` CU task, budget <= 15 CU; December ~`146.62` CU, hard stop `185` CU); `Active assignments: 0`, `Usage rate: 0.00/hr` confirmed after `colab stop`.
- **Method:** One subprocess per row (`reports/p3-maximin-active-cuda/run.py`), `torch.cuda.synchronize()` around every timed `maximin_design(..., method="interior", tol=1e-6)` call, peak VRAM via `torch.cuda.max_memory_allocated() / 2^20`, CPU float64 `maximin_certificate` re-check on all candidates for every `m <= 100 001` row.

## Row Results (6 CUDA + 2 Same-Host CPU)

| Row ID | Status | Wall (s) | Iters | Reason | Ratio Bound | Worst Eff. Lower | Support (>1e-9) | Peak VRAM (MiB) | CPU Recheck \|Δratio\| |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| `cuda:exp_decay:D:m100001` | PASS | 10.21 | 65 | certified | 0.9999999 | 0.7875406 | 310 | 333.76 | 6.7e-16 |
| `cuda:exp_decay:D:m1000001` | FAIL | 0.26 | — | — | — | — | — | 0.00 | — |
| `cuda:exp_decay:A:m100001` | PASS | 21.12 | 48 | certified | 0.9999999 | 0.6078176 | 242 | 333.76 | 8.6e-12 |
| `cuda:exp_decay:A:m1000001` | FAIL | 0.36 | — | — | — | — | — | 0.00 | — |
| `cuda:random:D:K200:m4000` | PASS | 43.58 | 80 | certified | 0.9999998 | 0.1389810 | 209 | 53.07 | 8.7e-11 |
| `cuda:random:D:K200:m100000` | PASS | 68.27 | 115 | certified | 1.0000000 | 0.1093010 | 262 | 1081.79 | 6.2e-10 |
| `cpu1t:exp_decay:D:m100001` | PASS | 5.64 | 71 | certified | 0.9999999 | 0.7875406 | 336 | 0.00 | 0.0e+00 |
| `cpu1t:exp_decay:A:m100001` | PASS | 12.98 | 49 | certified | 0.9999999 | 0.6078176 | 218 | 0.00 | 0.0e+00 |

Notes:
- Both `m = 1 000 001` rows failed immediately (`0.26 s` / `0.36 s`) with `ValueError: dimension exceeds output element budget/int64 limit` from `src/torchoed/_validation.py:20` (default `max_elements = 1_000_000` in the `approximate_design` / `weighted_information` budget guard rejects `m = 1 000 001` before any solver work).
- All four `m <= 100 001` CUDA rows and both same-host CPU rows certified to `ratio_bound >= 1 - 1e-6`, with CPU float64 `maximin_certificate` re-checks agreeing to `<= 6.2e-10` across all candidates.

## CUDA / CPU Wall-Time Ratio at m = 100 001 (Same-Host, 1 CPU Thread)

| Criterion | CUDA T4 (s) | CPU 1t (s) | CUDA / CPU | CPU / CUDA speedup |
|---|---:|---:|---:|---:|
| D | 10.21 | 5.64 | 1.811× | 0.552× |
| A | 21.12 | 12.98 | 1.627× | 0.615× |

## Findings & Next Change to Try

- Active-set maximin runs cleanly on CUDA at `m = 100 001` (`K = 60`, `333.8 MiB` peak VRAM) and at `K = 200, m = 100 000` (`68.27 s`, `1081.8 MiB` peak VRAM, `ratio_bound = 0.99999996`, re-checked on CPU to `6.2e-10`).
- On `exp_decay` at `m = 100 001`, T4 is `1.81×` slower than 1-thread CPU for D (`10.21 s` vs `5.64 s`) and `1.63×` slower for A (`21.12 s` vs `12.98 s`) because `_maximin_locals` runs `K = 60` sequential per-scenario `approximate_design` loops and the active-set inner interior-point solver operates on tiny active sets (`|S| ~ 200–350`), where CUDA kernel-launch latency dominates over `p = 2` arithmetic.
- **Next change to try:** (1) Lift or make configurable the `max_elements = 1_000_000` budget check in `src/torchoed/_validation.py` / `approximate_design` so `m >= 1 000 001` candidates are accepted without raising `ValueError`; (2) batch `_maximin_locals` across the `K` scenarios (or run small active-set `|S| <= 500` inner Newton solves on CPU while keeping only the full-candidate `m`-vector certificate scan on CUDA) to eliminate per-iteration GPU launch overhead.
