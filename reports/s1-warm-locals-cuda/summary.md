# S1-M2 Warm-Started `_maximin_locals` (#2145) on CUDA (#2158)

- **GPU / Driver:** Tesla T4 (15360 MiB), NVIDIA driver `580.82.07`
- **Python / PyTorch / CUDA:** `3.13.18` / `2.14.1+cu130` / CUDA `13.0`
- **Compute units:** `0.47 CU` this task (`150.92 -> 150.45 CU` balance; December total ≈ `150.77 CU`, hard stop 185); 0 active assignments confirmed after `colab stop`.
- **Frozen S1 input check:** `benchmarks/s1/cases.py --check` printed `Verified 5 frozen S1 inputs.` (`S1-M2` SHA-256 `ac8c18711be6607188b509b2845d95a3a196d9f685f8009b4a4210ee3d7166f6`).
- **Artifact integrity:** `results.json` (`4070 B`), SHA-256 `032fdc1efeccb689efbaf060b15905753052114cfd7f5bbfdb7f7809c1286d33`.
- **Libraries:**
  - (i) `main` at start: `c6e5d536712c86be68a423e0d3fb7e7d4526e4ea` (`#2152` not yet merged into `main`).
  - (ii) `#2145` PR head: `9adf3e3070c88473a4eea4c5b29874fb134bebc7` (`feat/2145-maximin-locals-warm`).
  - (iii) `warm + lazy`: `NOT_RUN` (`#2152` not yet merged into `main`).
- **Step 1 (`pytest -q tests/test_maximin_locals_warm.py` on CUDA host, library (ii)):** **PASS** (`2 passed in 1.88s`).

## Step 2 — S1-M2 CUDA Timings (1 warm-up + 1 timed call, `torch.cuda.synchronize()`)

| Library | Crit | `screen` | Wall (s) | `_maximin_locals` (s) | Locals share | `ratio_bound` | Reason |
|---|---|---|---:|---:|---:|---:|---|
| `main` (`c6e5d53`) | D | `False` | 19.480 | 2.850 | 14.6 % | 0.999999711891 | `certified` |
| `main` (`c6e5d53`) | D | `True` | 19.902 | 2.852 | 14.3 % | 0.999999711891 | `certified` |
| `main` (`c6e5d53`) | A | `False` | 88.498 | 61.580 | 69.6 % | 0.999999529579 | `certified` |
| `main` (`c6e5d53`) | A | `True` | 89.273 | 61.634 | 69.0 % | 0.999999529579 | `certified` |
| `warm_2145` (`9adf3e3`) | D | `False` | 28.853 | 4.669 | 16.2 % | 0.999999715760 | `certified` |
| `warm_2145` (`9adf3e3`) | D | `True` | 29.824 | 4.601 | 15.4 % | 0.999999715760 | `certified` |
| `warm_2145` (`9adf3e3`) | A | `False` | 135.049 | 108.543 | 80.4 % | 0.999999204853 | `certified` |
| `warm_2145` (`9adf3e3`) | A | `True` | 134.984 | 108.543 | 80.4 % | 0.999999204853 | `certified` |
| `warm + lazy` | — | — | `NOT_RUN` | — | — | — | `#2152` not merged |

## Next change to try

Unlike CPU (where `#2145` `w0 = w_prev` cut S1-M2 A by 23.1 %), on CUDA T4 `w0 = w_prev` is **slower** on both D (`19.48 -> 28.85 s`, locals `2.85 -> 4.67 s`) and A (`88.50 -> 135.05 s`, locals `61.58 -> 108.54 s`, now 80.4 % of total wall), while all 8 cells remain certified. On CUDA, `_maximin_locals` runs `K = 60` sequential per-scenario solves, each launching small kernels with host-device synchronization; warm-starting from the previous scenario's sparse solution increases the number of active-set/interior-point steps on GPU. The next change to try for CUDA A is **batching the `K = 60` local solves across scenarios** (or keeping `w0 = w_prev` CPU-only while batching CUDA locals) so GPU utilization is amortized across all `K` scenarios.
