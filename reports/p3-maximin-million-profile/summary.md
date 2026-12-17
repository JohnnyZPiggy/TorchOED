# P3 / P5 / RQ3 Time Split: Active-Set Maximin at m = 10^6 on CUDA vs CPU (#2075)

- **Library SHA:** `8b829a54f54d9d7274ba7c0c81ce18bca960f533` (`main`, containing #2069 and #2072)
- **Artifact SHA-256 (`results.json`, verified before `colab stop`):** `8805f397f59e965b876e591bd4288ed20ad2b5580c1cb13e357a93491869df88`
- **Hardware & versions:** Tesla T4 (`14912.69 MiB` usable, driver `580.82.07`), Python `3.13.18`, PyTorch `2.14.1+cu130`, CUDA `13.0`, same-host CPU `x86_64` (`2` vCPUs, `1` thread for CPU rows), `tol = 1e-6`, cap `1 800 s` per row, one subprocess per row.
- **Compute units:** Start `154.29` CU -> post-stop `154.20` CU (**`0.09` CU** task, budget ≤ 5 CU; December ≈ `147.00` CU, hard stop `185` CU); `Active assignments: 0`, `Usage rate: 0.00/hr` confirmed after `colab stop`.
- **Unwrapped parity vs #2072:** All four rows `certified` with identical `iterations` (`173` / `242` / `159` / `260`) and `ratio_bound` (`0.9999996` / `0.9999994` / `0.9999997` / `0.9999991`, max |Δ| < 1e-7).

## Row Summary

| Row ID | Status | Wall (s) | Iters | Reason | Ratio Bound | Peak VRAM (MiB) | Peak RSS (MiB) |
|---|---|---:|---:|---|---:|---:|---:|
| `cuda:exp_decay:D:m1000001` | PASS | 33.85 | 173 | certified | 0.9999996 | 3254.57 | 2355.43 |
| `cuda:exp_decay:A:m1000001` | PASS | 106.04 | 242 | certified | 0.9999994 | 3273.82 | 2356.34 |
| `cpu1t:exp_decay:D:m1000001` | PASS | 43.55 | 159 | certified | 0.9999997 | 0.00 | 4071.73 |
| `cpu1t:exp_decay:A:m1000001` | PASS | 129.27 | 260 | certified | 0.9999991 | 0.00 | 4729.68 |

## Phase Time Split (CUDA T4 vs Same-Host 1-Thread CPU)

`approximate_design` is nested inside `_maximin_locals` (reported separately as % of locals); `other = wall − (_maximin_locals + _maximin_interior + _maximin_evaluate)`. No `_maximin_interior` or `_maximin_evaluate` calls were nested inside `_maximin_locals`.

| Criterion | Phase | Calls | First-3 arg0 shapes | CUDA (s / % wall) | CPU 1t (s / % wall) | CUDA / CPU |
|---|---|---:|---|---:|---:|---:|
| **D** | `_maximin_locals` | 1 | `(60, 1000001, 2)` | 3.78 s (11.2%) | 12.77 s (29.3%) | 0.296× |
| D | ↳ `approximate_design` (in locals) | 60 | `(1000001, 2)` ×3 | 1.51 s (39.8% of locals) | 10.84 s (84.9% of locals) | 0.139× |
| **D** | `_maximin_interior` (sub-solves) | 4 | `(60, 258, 2)`, `(60, 248, 2)`, `(60, 447, 2)` | **20.31 s (60.0%)** | 7.47 s (17.2%) | **2.718×** |
| **D** | `_maximin_evaluate` (full scans) | 4 | `(60, 1000001, 2)` ×3 | 9.62 s (28.4%) | 20.78 s (47.7%) | 0.463× |
| **D** | `other` | — | — | 0.15 s (0.4%) | 2.52 s (5.8%) | 0.058× |
| **D** | **Total** | — | — | **33.85 s (100%)** | **43.55 s (100%)** | **0.777×** |
| **A** | `_maximin_locals` | 1 | `(60, 1000001, 2)` | **60.27 s (56.8%)** | **83.97 s (65.0%)** | 0.718× |
| A | ↳ `approximate_design` (in locals) | 60 | `(1000001, 2)` ×3 | 58.13 s (96.5% of locals) | 81.89 s (97.5% of locals) | 0.710× |
| **A** | `_maximin_interior` (sub-solves) | 3 | `(60, 508, 2)`, `(60, 214, 2)`, `(60, 413, 2)` | **37.60 s (35.5%)** | 26.36 s (20.4%) | **1.427×** |
| **A** | `_maximin_evaluate` (full scans) | 3 | `(60, 1000001, 2)` ×3 | 8.10 s (7.6%) | 17.10 s (13.2%) | 0.474× |
| **A** | `other` | — | — | 0.07 s (0.1%) | 1.84 s (1.4%) | 0.038× |
| **A** | **Total** | — | — | **106.04 s (100%)** | **129.27 s (100%)** | **0.820×** |

## Next Change to Try

The dominant CUDA phase differs by criterion, and both point to concrete host/kernel wins: for **D**, `_maximin_interior` on tiny active sets (`|S| = 248–447`, 4 calls) consumes **60.0 %** of CUDA wall (`20.31 s` vs `7.47 s` on 1-thread CPU, `2.72×` slower on GPU due to per-iteration launch overhead), while full-set `_maximin_evaluate` (`28.4 %`) and `_maximin_locals` (`11.2 %`) are already `2.16×` and `3.38×` faster on CUDA; for **A**, `_maximin_locals` consumes **56.8 %** of CUDA wall (`60.27 s`, with `96.5 %` in 60 serial `approximate_design` calls on `(1000001, 2)`), and `_maximin_interior` (`|S| = 214–508`, 3 calls) takes another **35.5 %** (`37.60 s` vs `26.36 s` on CPU, `1.43×` slower on GPU). The highest-leverage next `src/` change is to run small active-set `_maximin_interior` sub-solves on CPU when `|S|` is small (cutting D CUDA wall from ~33.9 s toward ~21 s and A by ~11 s immediately with identical float64 math), followed by accelerating A-criterion local solves inside `_maximin_locals` (e.g., `method="away"` or batched local solves for A, which currently accounts for 56.8 % of A CUDA time).
