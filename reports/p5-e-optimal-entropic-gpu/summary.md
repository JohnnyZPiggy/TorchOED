# #1364 `e_optimal_design` entropic vs adaptive CPU/CUDA to N=10^6 (NVIDIA L4): 17P / 1B / 2N
Library `e26d9e68` | driver `47b94506` (blob `c8e4092b`) | GPU: NVIDIA L4 (23034 MiB), cap `[8, 9]`, driver `580.82.07`
Python 3.13.18 | torch 2.14.1+cu130 | CUDA 13.0 | CPU: Intel Xeon @ 2.20GHz, 12 threads | float64, `tol=1e-3`, `max_iter=200000`

| Inst | N | Method | Dev | Status | Iter | Sec | Eff bound | Peak GPU MB |
|---|---:|---|---|---|---:|---:|---:|---:|
| Q | 10001 | entropic | cuda | PASS | 1570 | 6.438 | 0.999001 | 9.95 |
| Q | 10001 | adaptive | cuda | PASS | 5454 | 23.085 | 0.999000 | 9.87 |
| R | 10000 | entropic | cuda | PASS | 10356 | 54.713 | 0.999000 | 11.57 |
| R | 10000 | adaptive | cuda | PASS | 3761 | 18.725 | 0.999000 | 11.49 |
| Q | 100001 | entropic | cuda | PASS | 896 | 9.420 | 0.999001 | 21.41 |
| Q | 100001 | adaptive | cuda | PASS | 13813 | 94.453 | 0.999000 | 21.37 |
| R | 100000 | entropic | cuda | PASS | 12983 | 166.710 | 0.999000 | 38.93 |
| R | 100000 | adaptive | cuda | PASS | 9821 | 76.673 | 0.999000 | 38.13 |
| Q | 1000001 | entropic | cuda | PASS | 1201 | 99.607 | 0.999005 | 137.33 |
| Q | 1000001 | adaptive | cuda | PASS | 39618 | 1569.401 | 0.999000 | 137.70 |
| R | 1000000 | entropic | cuda | PASS | 17485 | 1684.589 | 0.999000 | 312.53 |
| R | 1000000 | adaptive | cuda | PASS | 24922 | 1164.627 | 0.999000 | 304.53 |
| Q | 10001 | entropic | cpu | PASS | 1570 | 5.994 | 0.999001 | — |
| Q | 10001 | adaptive | cpu | PASS | 5454 | 31.547 | 0.999000 | — |
| R | 10000 | entropic | cpu | PASS | 10356 | 34.667 | 0.999000 | — |
| R | 10000 | adaptive | cpu | PASS | 3761 | 29.070 | 0.999000 | — |
| Q | 100001 | entropic | cpu | PASS | 896 | 7.094 | 0.999001 | — |
| Q | 100001 | adaptive | cpu | BLOCKED | 8931* | 319.451* | 0.998192* | — |
| R | 100000 | entropic / adaptive | cpu | 2 NOT_RUN | — | — | — | — |

`*` `Q N=100001 adaptive cpu` stopped at the 5400 s science cap (partial iteration count and bound shown).

- **All 12/12 CUDA rows certify `0.999` on NVIDIA L4**, including all four `N = 10^6` rows (which were all BLOCKED at 900 s on Tesla T4 in #1341 / PR #1361).
- **Adaptive / entropic ratios (CUDA):** on `Q` (`p = 3`), entropic is dramatically faster and scales near-independently of `N`: `3.59x` faster (`3.47x` fewer iters) at `10^4`, `10.03x` (`15.42x` fewer iters) at `10^5`, and **`15.76x` faster (`32.99x` fewer iters: 1201 vs 39 618, 99.6 s vs 1569.4 s)** at `10^6`. On `R` (`p = 10`), adaptive finishes faster in wall time (`0.34x`, `0.46x`, `0.69x`), even though entropic overtakes adaptive in iteration count at `10^6` (`17 485` vs `24 922`, `1.43x` fewer iters) because entropic's per-iteration cost on `p = 10` is ~2x higher.
- **CPU/CUDA speed & agreement (5 completed pairs, 12-thread Xeon vs L4):** `Q 1e4` `0.93x` (entropic) / `1.37x` (adaptive); `R 1e4` `0.63x` (entropic) / `1.55x` (adaptive); `Q 1e5` `0.75x` (entropic). Max `|eb_cuda - eb_cpu|`: `5.11e-15` across all four `10^4` pairs, `6.92e-10` on `Q 1e5` entropic (value diff `9.25e-13`).
- **Results SHA-256 (`40d276a0` pushed before stop):** `9d96ecd3e9337f87e681af0f7b35bf5d1feb1c0b64a299b4fbcb38d69dcd2cbd` (14030 B); readback: 0 sessions, 0 active assignments.
- **CU:** task `4.45` displayed / `4.51` conservative (cap 45); December `98.97` displayed / `104.36` conservative of 200 (hard 185); balance `195.81 CU`.
- **Next change to try:** integrate §190 `screen_e` safe candidate screening inside `e_optimal_design` (especially for `method="entropic"` on `p = 10`) to drop inactive candidates during the run and cut `R N=10^6` wall time by > 5x, or benchmark on A100/H100 when available for higher FP64 throughput.
