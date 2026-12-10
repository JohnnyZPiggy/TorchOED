# #1394 `approximate_design(method="away")` D/A/I CPU/CUDA to m=10^7 (NVIDIA L4): 16P / 1B / 4N
Library `86278bcf` | driver `65f848b9` (blob `f2bc0475`) | GPU: NVIDIA L4 (23034 MiB), cap `[8, 9]`, driver `580.82.07`
Python 3.13.18 | torch 2.14.1+cu130 | CUDA 13.0 | CPU: Intel Xeon @ 2.20GHz, 12 threads | float64, `p=10`, `tol=1e-6`, `max_iter=200000`

## Per-row results

| m | Seed | Crit | Dev | Status | Iter | Sec | Value | Eff bound | Peak GPU MB |
|---:|---:|---|---|---|---:|---:|---:|---:|---:|
| 1000000 | 0 | D | cuda | PASS | 1960 | 6.828 | 13.873675 | 0.99999901 | 368.53 |
| 1000000 | 0 | A | cuda | PASS | 4212 | 33.608 | -2.516102 | 0.99999901 | 536.54 |
| 1000000 | 0 | I | cuda | PASS | 4297 | 34.221 | -2.516133 | 0.99999907 | 536.54 |
| 1000000 | 1 | D | cuda | PASS | 1506 | 4.803 | 14.085618 | 0.99999901 | 368.53 |
| 1000000 | 1 | A | cuda | PASS | 2724 | 21.760 | -2.476162 | 0.99999908 | 536.54 |
| 1000000 | 1 | I | cuda | PASS | 3211 | 25.562 | -2.473747 | 0.99999901 | 536.54 |
| 1000000 | 2 | D | cuda | PASS | 2391 | 7.596 | 13.524882 | 0.99999902 | 368.53 |
| 1000000 | 2 | A | cuda | PASS | 9958 | 79.085 | -2.601672 | 0.99999905 | 536.54 |
| 1000000 | 2 | I | cuda | PASS | 10229 | 81.197 | -2.600779 | 0.99999903 | 536.54 |
| 1000000 | 0 | D | cpu | PASS | 1960 | 19.878 | 13.873675 | 0.99999901 | — |
| 1000000 | 0 | A | cpu | PASS | 4212 | 297.685 | -2.516102 | 0.99999901 | — |
| 1000000 | 0 | I | cpu | PASS | 4297 | 306.022 | -2.516133 | 0.99999907 | — |
| 10000000 | 0 | D | cuda | PASS | 3058 | 89.870 | 14.926835 | 0.99999905 | 3608.53 |
| 10000000 | 0 | A | cuda | PASS | 12037 | 935.552 | -2.261506 | 0.99999905 | 5288.54 |
| 10000000 | 0 | I | cuda | PASS | 12104 | 944.588 | -2.261651 | 0.99999905 | 5288.54 |
| 10000000 | 1 | D | cuda | PASS | 5570 | 163.442 | 14.944745 | 0.99999900 | 3608.53 |
| 10000000 | 1 | A | cuda | BLOCKED* | — | — | — | — | — |
| 10000000 | 1–2 | I / D,A,I | cuda | 4 NOT_RUN | — | — | — | — | — |

`*` The L4 session stopped at ~04:22 UTC (~3960 s elapsed) while `(m=10^7, seed=1, A, cuda)` was `RUNNING` (started `04:06:12 UTC`). Raw `results.json` is preserved verbatim (`status: "RUNNING"`).

## Seed spread (CUDA)

| m | Crit | n_pass | Median [min, max] sec | Median [min, max] iter | Min eff bound |
|---:|---|---:|---|---|---:|
| 1000000 | D | 3/3 | 6.828 [4.803, 7.596] | 1960 [1506, 2391] | 0.99999901 |
| 1000000 | A | 3/3 | 33.608 [21.760, 79.085] | 4212 [2724, 9958] | 0.99999901 |
| 1000000 | I | 3/3 | 34.221 [25.562, 81.197] | 4297 [3211, 10229] | 0.99999901 |
| 10000000 | D | 2/3 | 126.656 [89.870, 163.442] | 4314 [3058, 5570] | 0.99999900 |
| 10000000 | A | 1/3 | 935.552 [935.552, 935.552] | 12037 [12037, 12037] | 0.99999905 |
| 10000000 | I | 1/3 | 944.588 [944.588, 944.588] | 12104 [12104, 12104] | 0.99999905 |

## Key findings

- **All 16/16 completed rows certify `0.999999`**, including all three criteria (**D, A, I**) at `m = 10^7` (`p = 10`) on NVIDIA L4 (`3.61 GB` peak VRAM for D; `5.29 GB` for A/I, well within 23 GB).
- **Same-host CPU vs CUDA at `m = 10^6` (seed 0, 12-thread Xeon vs L4):** identical iteration counts on all three criteria; CUDA is **`2.91x` faster on D** (`19.88 s` vs `6.83 s`), **`8.86x` faster on A** (`297.69 s` vs `33.61 s`), and **`8.94x` faster on I** (`306.02 s` vs `34.22 s`). Max `|eb_cuda - eb_cpu| = 6.66e-15`, max relative value diff `= 6.88e-15`.
- **Scaling `10^6 -> 10^7` (seed 0, CUDA):** D `6.83 s -> 89.87 s` (`13.2x`, `1.56x` iters); A `33.61 s -> 935.55 s` (`27.8x`, `2.86x` iters); I `34.22 s -> 944.59 s` (`27.6x`, `2.82x` iters). Seed-to-seed spread at `10^6` is `1.58x` on D and `3.63x` / `3.18x` on A/I.
- **Results SHA-256:** `195b9dc93f2a5cc9977209a88561ee0e3596ff1d421502b3cbb1b9c3716cb01c` (`10952` B); readback: 0 sessions, 0 active assignments.
- **CU:** task `3.10` displayed / `3.15` conservative (cap 30); December `102.07` displayed / `107.51` conservative of 200 (hard 185); balance `192.71 CU`.
- **Next change to try:** enable §189 / §193 safe candidate screening (`screen_every=k`, #1338) inside `approximate_design(method="away")` so inactive rows are pruned early and `m = 10^7` A/I wall time drops by an order of magnitude, or re-run the remaining `10^7` seeds on A100/H100 for higher FP64 throughput.
