# W23 exact GPU run6 (#1165): 17/24 PASS, 7/24 BLOCKED (NVIDIA A100-SXM4-40GB)
Library `70994ad4bb3ff233e997b0ae5c264c44c4708f2d`; adapter `f8bf943ec51f09590097f6ef7338a1cf23b37174`; driver exited cleanly (`rc=0`, `12635.17s` science) after `U/100000/I/cpu` hit the frozen `7200s` pair `SIGALRM` budget (`U/100000/I/cuda` finished in `2475.10s`).
Driver `bench.py` (64 lines, Git blob `ad8b32697e3a6481860a29fb94c3d3b8ccf4b139`): exact 2-line diff from run5 blob `e5aa807f94b6fba86af3c3532c4614c9723ae8ec` (lines 4 and 15); frozen cells/seeds/scoring/tolerances.
Hardware: NVIDIA A100-SXM4-40GB (`40960 MiB`, cc `8.0`, driver `580.82.07`); Python `3.13.16`, torch `2.14.1+cu130`, CUDA `13.0`; Colab CLI `0.7.4`; Intel Xeon `2.20 GHz`, `12` threads.
Unstructured exact A/I CUDA completed: **6/6 PASS** (`U/1000`, `U/10000`, `U/100000` A and I, zero CUDA exceptions). Paired CPU vs CUDA: **5/5 completed pairs PASS** (`ids_equal=true`, `objective_difference=0.0` at rtol `1e-10`).
Shared CPU rescoring: **17/17 PASS**, max abs diff `3.55e-15`. W12 CPU reproduction (B4/S4 D/A/I): **6/6 PASS**, max abs diff `3.55e-15`. No pooling with run4 (#991), run5 (#1145), or #879.
| case/m | crit | CPU s (status) | CUDA s (status) | peak GPU (B) | CPU/CUDA | ids_eq | obj_diff |
|---|---|---|---|---|---|---|---|
| B4/81 | D | 1.938 (PASS) | BLOCKED | — | NOT_RUN | — | — |
| B4/81 | A | 4.038 (PASS) | BLOCKED | — | NOT_RUN | — | — |
| B4/81 | I | 2.965 (PASS) | BLOCKED | — | NOT_RUN | — | — |
| S4/81 | D | 4.076 (PASS) | BLOCKED | — | NOT_RUN | — | — |
| S4/81 | A | 4.870 (PASS) | BLOCKED | — | NOT_RUN | — | — |
| S4/81 | I | 3.567 (PASS) | BLOCKED | — | NOT_RUN | — | — |
| U/1000 | A | 1.988 (PASS) | 2.264 (PASS) | 535,501,312 | 0.88x | true | 0.0 |
| U/1000 | I | 7.683 (PASS) | 0.695 (PASS) | 580,963,328 | 11.06x | true | 0.0 |
| U/10000 | A | 202.529 (PASS) | 16.617 (PASS) | 421,500,416 | 12.19x | true | 0.0 |
| U/10000 | I | 118.253 (PASS) | 8.740 (PASS) | 418,713,088 | 13.53x | true | 0.0 |
| U/100000 | A | 4230.205 (PASS) | 821.907 (PASS) | 419,072,000 | 5.15x | true | 0.0 |
| U/100000 | I | BLOCKED (7200s pair) | 2475.105 (PASS) | 419,705,344 | NOT_RUN | — | — |
Structured B4/S4 CUDA 6/6 BLOCKED verbatim: existing CPU-only guards (`ValueError: blocked search requires CPU float64 features` / `split-plot search requires CPU float64 features`).
`U/100000/I/cpu` hit `TimeoutError: first of7200s pair/18000s science budget reached` after `U/100000/I/cuda` consumed `2475.10s` of the shared `7200s` pair budget (~`4725s` left for CPU).
Full per-path objectives, efficiency floors, design IDs, peak GPU bytes, and verbatim exceptions are recorded in `results.json`.
Prechecks: authenticated Colab CLI PASS (`264.04` CU, `0` sessions, `0` assignments, `0.00/hr`). Allocation first attempt: A100 allocated (`sae-exact1165-a100`, `9.59` CU/hr, science deadline `2026-12-06T10:35:00Z`).
Artifact custody: final poll (`09:34:51Z`) remote `/content/g1-crossover-run6.json` and local `reports/w23-exact-gpu-run6/results.json` match (`32965` B, SHA-256 `a71a120a0b69b12aa97a6366f41e08f22024561b653cc3d3e59a14b9d3831ef1`); committed & pushed before `colab stop`.
CU accounting: balance `264.04 -> 229.06` CU; task `34.98` displayed / `35.51` conservative CU (<= `50` CU cap); December `65.83` displayed / `69.64` conservative CU (of `200` budget, `185` hard stop).
Colab runtime released: yes (`colab stop` at `09:35:50Z`; fresh authenticated readback `0` sessions, `0` assignments, `0.00/hr`).
Next change to try: optimize `_linear_screen` / `_linear_closed_terms` for `m = 10^5` I-optimality (or give `U/100000/I/cpu` a standalone pair budget) so both `m = 10^5` A and I pairs finish well under 1 h on CPU and CUDA.
