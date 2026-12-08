# #1202 run 1 CPU/CUDA A curves + m=10^7 probe: BLOCKED (43/52 PASS)
Library `71f32e37e86231273071950228c583cd7e22c007`; driver commit `865173643b4a32149d8e5ca854beabd17997e407`; blob `fe1260f4bfc4e4cd1e06045300691f5ace4b30c8` (+17/-13 vs run-1).
GPU: NVIDIA L4 (23034 MiB), capability `[8, 9]`, driver `580.82.07`; Python 3.13.16, torch 2.14.1+cu130, CUDA 13.0; Colab CLI 0.7.4.
CPU: Intel(R) Xeon(R) CPU @ 2.20GHz, 12 threads; p=10, float64, tol=1e-6; generation/transfer excluded; CUDA synchronized.
Part (a) A curves (40/40 PASS, seeds 0-4):
| m | criterion | method | CPU median [min, max] s (n) | CUDA median [min, max] s (n) | CUDA/CPU speed |
|---:|---|---|---|---:|---:|
| 100000 | A | pairwise | 19.878 [9.514, 34.895] (5) | 8.498 [3.780, 15.391] (5) | 2.27x |
| 100000 | A | away | 30.269 [14.876, 82.425] (5) | 11.734 [5.508, 29.200] (5) | 2.76x |
| 1000000 | A | pairwise | 177.503 [120.569, 465.326] (5) | 29.381 [19.808, 75.621] (5) | 6.09x |
| 1000000 | A | away | 312.093 [200.386, 738.371] (5) | 34.712 [22.353, 81.738] (5) | 9.02x |
Comparison vs run-1 A on A100 (`reports/p5-approx-curves-gpu/summary.md`, different GPU/session): run-1 CUDA/CPU was 2.79x/5.28x (10^5 pairwise/away) and 32.35x/31.28x (10^6); on L4 post-#1118, A/away is 1.18x A/pairwise at 10^6 CUDA (vs 1.99x pre-#1118 on A100).
Part (b) m=10^7 CUDA-only (3/12 PASS, 1 RUNNING, 8 NOT_RUN; seeds 0-2):
| m | criterion | method | CUDA median [min, max] s (n) | peak GPU bytes |
|---:|---|---|---:|---:|
| 10000000 | D | pairwise | 78.833 [78.833, 78.833] (1) | 3616533504 (3616.5 MB) |
| 10000000 | D | away | 90.659 [90.659, 90.659] (1) | 3688531968 (3688.5 MB) |
| 10000000 | A | pairwise | 809.877 [809.877, 809.877] (1) | 6248542720 (6248.5 MB) |
| 10000000 | A | away | RUNNING seed 0 (0 PASS) | — |
Agreement: bounds >= 1-1e-6 met 43/43 PASS rows (min 0.999999006071); max |CUDA-CPU|/|CPU| = 1.587e-14 (n=20); max |away-pairwise|/|pairwise| = 9.208e-12 (n=21).
Status: BLOCKED — Colab reclaimed `sae-p51202-l4` between 01:45:05Z and 02:00:19Z (~70 min after last foreground kernel exec); last snapshot downloaded 01:45:01Z.
Results SHA-256 (remote = local): `5dcb9dad04cfc627cf469dc843a8b43124b85d8644ace9a26c30ac7110dd85b5` (27036 bytes); readback 0 sessions, 0 active assignments, 0.00 CU/hr, balance 212.55 CU.
CU: task = 4.37 displayed / 4.66 conservative (cap 30); December = 82.34 displayed / 87.00 conservative of 200 (hard stop 185).
Next change to try: keep Colab kernel active with periodic foreground exec (or run m=10^7 on A100/H100 with higher FP64 throughput) to complete all 12 m=10^7 rows within 2 h.
