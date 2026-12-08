# #1202 run 2 CPU/CUDA curves + m=10^7 probe: BLOCKED (43/52 PASS, 1 RUNNING, 8 NOT_RUN)
Library `71f32e37e86231273071950228c583cd7e22c007`; driver commit `865173643b4a32149d8e5ca854beabd17997e407`, blob `fe1260f4bfc4e4cd1e06045300691f5ace4b30c8` (+17/-13 lines vs run 1).
GPU: NVIDIA L4 (23034 MiB), capability `[8, 9]`, driver `580.82.07` (A100 unavailable -> L4); Python 3.13.16, torch 2.14.1+cu130, CUDA 13.0.
CPU: Intel(R) Xeon(R) CPU @ 2.20GHz, 12 threads; p=10, float64, tol=1e-6; generation/transfer excluded; CUDA synchronized.
| m | criterion | method | CPU median [min, max] s (n) | CUDA median [min, max] s (n) | CUDA/CPU speed | Peak GPU MB |
|---:|---|---|---|---:|---:|---:|
| 100000 | A | pairwise | 19.878 [9.514, 34.895] (5) | 8.498 [3.780, 15.391] (5) | 2.27x | 70.1 |
| 100000 | A | away | 30.269 [14.876, 82.425] (5) | 11.734 [5.508, 29.200] (5) | 2.76x | 61.3 |
| 1000000 | A | pairwise | 177.503 [120.569, 465.326] (5) | 29.381 [19.808, 75.621] (5) | 6.09x | 624.5 |
| 1000000 | A | away | 312.093 [200.386, 738.371] (5) | 34.712 [22.353, 81.738] (5) | 9.02x | 536.5 |
| 10000000 | D | pairwise | — | 78.833 [78.833, 78.833] (1) | — | 3616.5 |
| 10000000 | D | away | — | 90.659 [90.659, 90.659] (1) | — | 3688.5 |
| 10000000 | A | pairwise | — | 809.877 [809.877, 809.877] (1) | — | 6248.5 |
Comparison vs run-1 A100 (`reports/p5-approx-curves-gpu/summary.md`, different session/GPU): A100 gave 2.79x/5.28x (m=10^5) and 32.35x/31.28x (m=10^6); post-#1118 on L4 cuts A/away vs A/pairwise CUDA ratio at m=10^6 from ~1.99x to 1.18x (34.7s vs 29.4s).
m=10^7 CUDA rows: seed 0 D pairwise (78.8s, 3.62 GB), D away (90.7s, 3.69 GB), and A pairwise (809.9s, 6.25 GB) passed with no OOM; seed 0 A away and seeds 1-2 were interrupted when Colab reclaimed the L4 VM at ~95 min.
Agreement (43 PASS rows): all met bound >= 1-1e-6; max |CUDA-CPU|/|CPU| = 1.587e-14; max |away-pairwise|/|pairwise| = 9.208e-12.
Results SHA-256 (remote = local): `5dcb9dad04cfc627cf469dc843a8b43124b85d8644ace9a26c30ac7110dd85b5` (27036 bytes).
Cleanup: session `sae-p51202-l4` released by server before 01:55:30Z readback; 0 sessions, 0 active assignments, 0.00 CU/hr, balance 212.55 CU.
CU: task = 4.37 displayed / 4.45 conservative (cap 30); December = 82.34 displayed / 86.79 conservative of 200 (hard stop 185).
Next change to try: retry m=10^7 seeds 0-2 on A100 (higher FP64 throughput) or keepalive-ping the Jupyter kernel every 15 min on L4 to prevent 90-min idle reclaim.
