# #1241 run 4 CUDA m=10^7 remaining 3 A rows (2400 s limit): PASS (3/3 PASS)
Library `71f32e37e86231273071950228c583cd7e22c007`; driver commit `3432c875a36d9ea85ee3c161d5d94583880508dc`; blob `1d49ebdfe0b2490735b5853ea97e57c4250a1431` (+10/-11 vs run-3).
GPU: Tesla T4 (15360 MiB), capability `[7, 5]`, driver `580.82.07`; Python 3.13.16, torch 2.14.1+cu130, CUDA 13.0; Colab CLI 0.7.4.
CPU: Intel(R) Xeon(R) CPU @ 2.00GHz, 2 threads; m=10^7, p=10, float64, tol=1e-6; generation/transfer excluded; CUDA synchronized.
Grid: (seed 1, A, pairwise), (seed 1, A, away), (seed 0, A, away) = 3 CUDA rows (2400 s row limit, 2 h science timer; completed in 5011.0 s).
| seed | criterion | method | status | seconds | iterations | peak GPU bytes | efficiency_bound |
|---:|---|---|---|---:|---:|---:|---:|
| 1 | A | pairwise | PASS | 1627.176 | 7467 | 6168542208 (6168.5 MB) | 0.999999000070 |
| 1 | A | away | PASS | 1860.725 | 14799 | 5368538112 (5368.5 MB) | 0.999999037172 |
| 0 | A | away | PASS | 1513.948 | 12037 | 5368537088 (5368.5 MB) | 0.999999052452 |
Run-3 T4 PASS comparison (`reports/p5-approx-curves-gpu-run3/summary.md`, different session/GPU instance: Tesla T4): seed 2 A pairwise 597.177 s (6248.5 MB), A away 662.115 s (5368.5 MB).
Agreement: bounds >= 1-1e-6 met 3/3 PASS rows (min 0.999999000070); seed 1 |away - pairwise| / |pairwise| = 1.771e-12 (both bounds met).
Status: PASS — all 3 previously timed-out m=10^7 A rows completed within the 2400 s limit on T4 (peak 6.17 GB <= 15.36 GB; no OOM, no timeout).
Results SHA-256 (remote = local, committed & pushed in `8e22363` before `colab stop`): `05c42ea41a44809bb5d6e2ce9ff43dd549275044f518b154cd8acf884b6a9814` (2192 bytes).
Readback after stop (`2026-12-08T09:09:03Z`): 0 sessions, 0 active assignments, 0.00 CU/hr, balance 208.43 CU.
CU: task = 2.06 displayed / 2.08 conservative (cap 25); December = 86.46 displayed / 91.27 conservative of 200 (hard stop 185).
Next change to try: test full-rate FP64 on A100/H100 when available, or profile away-step active-set overhead at m=10^7.
