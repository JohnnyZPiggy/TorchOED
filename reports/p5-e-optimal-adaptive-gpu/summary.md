# #1341 `e_optimal_design` adaptive vs extragradient, CPU vs CUDA (Tesla T4)
GPU: Tesla T4 (cap 7.5, 15360 MiB, driver 580.82.07) | CPU: Intel(R) Xeon(R) CPU @ 2.00GHz (2 threads) | Python 3.13.16 | torch 2.14.1+cu130 | CUDA 13.0 | lib `3f838fa2` | science 5400.0 s
Status: 10 PASS, 5 BLOCKED (4 CUDA 900 s row cap at N≈1e6, 1 CPU 5400 s science cap), 9 NOT_RUN; CU: task 1.80 displayed / 2.09 conservative (Dec 94.52 / 99.88 of 200).
| Inst | N | Method | CUDA it | CUDA s | CUDA eb | CPU it | CPU s | CPU eb | CPU/CUDA |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Q | 10001 | adaptive | 5454 | 29.99 | 0.999000 | 5454 | 33.41 | 0.999000 | 1.11x |
| Q | 10001 | extragradient | 20000 | 67.83 | 0.985112 | 20000 | 81.24 | 0.985112 | 1.20x |
| Q | 100001 | adaptive | 13813 | 263.91 | 0.999000 | BLOCKED | - | - | - |
| Q | 100001 | extragradient | 20000 | 270.64 | 0.962276 | NOT_RUN | - | - | - |
| Q | 1000001 | adaptive | BLOCKED | >900 | - | NOT_RUN | - | - | - |
| Q | 1000001 | extragradient | BLOCKED | >900 | - | NOT_RUN | - | - | - |
| R | 10000 | adaptive | 3761 | 24.21 | 0.999000 | NOT_RUN | - | - | - |
| R | 10000 | extragradient | 20000 | 84.81 | 0.998296 | NOT_RUN | - | - | - |
| R | 100000 | adaptive | 9821 | 222.28 | 0.999000 | NOT_RUN | - | - | - |
| R | 100000 | extragradient | 20000 | 324.63 | 0.995909 | NOT_RUN | - | - | - |
| R | 1000000 | adaptive | BLOCKED | >900 | - | NOT_RUN | - | - | - |
| R | 1000000 | extragradient | BLOCKED | >900 | - | NOT_RUN | - | - | - |
Iteration ratios `extragradient/adaptive`: Q 10001 3.67x (CUDA & CPU), Q 100001 1.45x (CUDA), R 10000 5.32x (CUDA), R 100000 2.04x (CUDA); `adaptive` certified >= 0.999 on all 5 completed adaptive rows while `extragradient` hit `max_iter=20000` on all 5.
Agreement max `|eb_cuda - eb_cpu|` (Q N=10001): `6.66e-16` (adaptive), `3.44e-15` (extragradient); peak GPU bytes 9.71–37.41 MB.
Next change to try: run on L4/A100 (higher float64 throughput to complete N≈1e6 within 900 s), add `method="entropic"` once #1277 merges, and test §190 `screen_e` inside the solver.
