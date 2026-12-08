# #1227 run 3 CUDA m=10^7 remaining 9 rows: BLOCKED (6/9 PASS, 3/9 RowTimeout)
Library `71f32e37e86231273071950228c583cd7e22c007`; driver commit `d967e43984f404bdf5d03a4eab1eab1e7eb4c5eb`; blob `86a7de6b206a7255c949969f886b85407335ad9f` (+12/-10 vs run-2).
GPU: Tesla T4 (15360 MiB), capability `[7, 5]`, driver `580.82.07`; Python 3.13.16, torch 2.14.1+cu130, CUDA 13.0; Colab CLI 0.7.4.
CPU: Intel(R) Xeon(R) CPU @ 2.00GHz, 2 threads; m=10^7, p=10, float64, tol=1e-6; generation/transfer excluded; CUDA synchronized.
Grid: (seed 0, A, away) + seeds 1–2 × (D, A) × (pairwise, away) = 9 CUDA rows (1200 s row limit, 2 h science timer; completed in 5683.3 s).
| criterion | method | PASS median [min, max] s (n / total) | max peak GPU bytes | status notes |
|---|---|---|---:|---|
| D | pairwise | 205.497 [124.412, 286.582] (2 / 2) | 3688533504 (3688.5 MB) | seeds 1, 2 PASS |
| D | away | 200.109 [115.035, 285.184] (2 / 2) | 3688532480 (3688.5 MB) | seeds 1, 2 PASS |
| A | pairwise | 597.177 [597.177, 597.177] (1 / 2) | 6248542208 (6248.5 MB) | seed 2 PASS; seed 1 RowTimeout (1200.0 s) |
| A | away | 662.115 [662.115, 662.115] (1 / 3) | 5368536576 (5368.5 MB) | seed 2 PASS; seeds 0, 1 RowTimeout (1199.7, 1200.0 s) |
Run-2 seed-0 comparison (`reports/p5-approx-curves-gpu-run2/summary.md`, different session/GPU: NVIDIA L4): D pairwise 78.833 s (3616.5 MB), D away 90.659 s (3688.5 MB), A pairwise 809.877 s (6248.5 MB), A away RUNNING when reclaimed.
Agreement: bounds >= 1-1e-6 met 6/6 PASS rows (min 0.999999001135); max |away-pairwise|/|pairwise| = 6.144e-12 (n=3: D max 6.144e-12, A 1.853e-12).
Status: BLOCKED — 3/9 rows hit the 1200 s RowTimeout on T4 (FP64-limited); no OOM (peak 6.25 GB <= 15.36 GB), no VM reclaim.
Results SHA-256 (remote = local, committed & pushed in `58a796d` before `colab stop`): `b31d57ca791d5fe530e29d627d3c61dd6b90ebc853ae2f5a47e1e05c2e5489ad` (6151 bytes).
Readback after stop (`2026-12-08T04:37:36Z`): 0 sessions, 0 active assignments, 0.00 CU/hr, balance 210.49 CU.
CU: task = 2.06 displayed / 2.19 conservative (cap 30); December = 84.40 displayed / 89.19 conservative of 200 (hard stop 185).
Next change to try: run the 3 timed-out m=10^7 A rows on A100/H100 (full-rate FP64) or raise the per-row limit above 1200 s for T4/L4.
