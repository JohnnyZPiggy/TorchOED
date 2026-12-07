# #1119 run 5 CPU/CUDA curves: PASS (120/120)
Library `d0fe995ddacb42b381ce79f790961eb9cf15d048`; driver commit `a3454e080a3ccfdb1db8e803b77600285e5a4306`; blob `afd37d4160a621d459fa44d121c62f7412326950` (unchanged).
GPU: NVIDIA A100-SXM4-40GB (40960 MiB), capability `[8, 0]`, driver `580.82.07`; Python 3.13.16, torch 2.14.1+cu130, CUDA 13.0; Colab CLI 0.7.4.
CPU: Intel(R) Xeon(R) CPU @ 2.20GHz, 12 threads; p=10, float64, tol=1e-6, seeds 0-4; generation/transfer excluded; CUDA synchronized; science 4195.8 s.
| m | criterion | method | CPU median [min, max] s (n) | CUDA median [min, max] s (n) | CUDA/CPU speed |
|---:|---|---|---|---:|---:|
| 10000 | D | pairwise | 1.469 [0.588, 1.676] (5) | 1.885 [1.051, 2.951] (5) | 0.56x |
| 10000 | D | away | 2.660 [0.852, 3.973] (5) | 2.949 [1.422, 4.539] (5) | 0.61x |
| 10000 | A | pairwise | 4.434 [1.960, 5.929] (5) | 4.401 [3.616, 10.023] (5) | 0.58x |
| 10000 | A | away | 5.378 [3.421, 12.250] (5) | 4.469 [3.990, 12.197] (5) | 0.87x |
| 100000 | D | pairwise | 3.742 [2.772, 4.961] (5) | 2.030 [1.738, 2.946] (5) | 1.84x |
| 100000 | D | away | 4.053 [3.172, 5.687] (5) | 3.023 [2.677, 3.809] (5) | 1.32x |
| 100000 | A | pairwise | 18.189 [6.682, 31.012] (5) | 6.131 [2.714, 11.114] (5) | 2.79x |
| 100000 | A | away | 33.435 [16.769, 81.565] (5) | 6.331 [2.955, 15.422] (5) | 5.28x |
| 1000000 | D | pairwise | 16.336 [14.710, 20.894] (5) | 1.802 [1.551, 2.424] (5) | 8.62x |
| 1000000 | D | away | 23.848 [17.586, 29.867] (5) | 2.606 [2.006, 3.142] (5) | 9.13x |
| 1000000 | A | pairwise | 168.632 [135.499, 435.479] (5) | 5.227 [3.894, 13.461] (5) | 32.35x |
| 1000000 | A | away | 325.811 [211.221, 768.199] (5) | 10.414 [6.766, 24.608] (5) | 31.28x |
CUDA/CPU speed = median paired CPU_s / CUDA_s over n=5 seeds; peak GPU memory 624.5 MB (m=1000000, A, pairwise).
Agreement: bounds >= 1-1e-6 met 120/120 (min 0.999999000391); max |CUDA-CPU|/|CPU| = 5.479e-12; max |away-pairwise|/|pairwise| = 1.297e-11.
Results SHA-256 (remote = local): `2b1164cfac8b886c8c88d085c700e498d8a40967d7df356bd7267e14b4e2df96` (71132 bytes); custody commit `9b62f272` pushed before stop.
Cleanup: session `sae-p51119r5-a100` stopped 2026-12-07T20:51:41Z; readback 0 sessions, 0 active assignments, 0.00 CU/hr, balance 216.92 CU.
CU: run 5 = 12.14 displayed / 12.65 conservative (cap 30); December = 77.97 displayed / 82.34 conservative of 200 (hard stop 185).
Runs 1-4 (Codex, T4): run 1 BLOCKED custody FAIL (`633a0360`), run 2 NOT_RUN, run 3 BLOCKED 74/120 PASS (`2c92d151`), run 4 RUNNING 82/120 PASS (`1f2952c3`).
Next change to try: re-run on post-#1118 main (rank-one A/I away updates) to cut A/away cost (currently ~2x pairwise at m=10^6), then probe m=10^7 on A100.
