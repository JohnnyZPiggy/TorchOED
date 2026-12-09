# #1328 `approximate_design(method="multiplicative")` vs `away`, CPU vs CUDA (Tesla T4)
GPU: Tesla T4 (cap 7.5, 15360 MiB, driver 580.82.07) | CPU: Intel(R) Xeon(R) CPU @ 2.00GHz (2 threads) | Python 3.13.16 | torch 2.14.1+cu130 | CUDA 13.0 | lib `c37c6290` | science 7200.0 s
Status: 39 PASS, 20 BLOCKED (14 `I` missing `B`, 5 CPU 900 s row cap, 1 CUDA 7200 s science cap), 13 NOT_RUN; CU: task 2.83 displayed / 2.88 conservative (Dec 92.72 / 97.79 of 200).
| m | Crit | Method | Dev | Status | Median [min, max] s | Med it | Peak GPU B |
|---:|---|---|---|---|---|---:|---:|
| 1e4 | D | multiplicative | cuda | 3P | 2.55 [2.52, 7.47] | 3110 | 11164160 |
| 1e4 | D | multiplicative | cpu | 3P | 6.10 [2.92, 21.98] | 3110 | 0 |
| 1e4 | A | multiplicative | cuda | 3P | 8.56 [6.97, 14.20] | 8950 | 12046848 |
| 1e4 | A | multiplicative | cpu | 3P | 77.30 [62.40, 139.33] | 8950 | 0 |
| 1e4 | D | away | cuda | 3P | 1.60 [1.59, 4.50] | 1155 | 12133888 |
| 1e4 | D | away | cpu | 3P | 2.66 [0.94, 4.36] | 1155 | 0 |
| 1e5 | D | multiplicative | cuda | 3P | 41.95 [25.46, 105.32] | 8561 | 34923008 |
| 1e5 | D | multiplicative | cpu | 3P | 135.61 [80.99, 341.90] | 8561 | 0 |
| 1e5 | A | multiplicative | cuda | 3P | 78.28 [73.01, 89.12] | 13040 | 43725312 |
| 1e5 | A | multiplicative | cpu | 3B | >900 s (row cap) | - | 0 |
| 1e5 | D | away | cuda | 3P | 3.84 [3.80, 4.25] | 2093 | 45332992 |
| 1e5 | D | away | cpu | 3P | 8.36 [6.18, 9.03] | 2093 | 0 |
| 1e6 | D | multiplicative | cuda | 2P/1N | 156.17 [110.30, 202.04] | 3419 | 272522240 |
| 1e6 | D | multiplicative | cpu | 1P/1B/1N | 562.00 [562.00, 562.00] | 2443 | 0 |
| 1e6 | A | multiplicative | cuda | 1P/1B/1N | 332.37 [332.37, 332.37] | 5830 | 368524800 |
| 1e6 | A | multiplicative | cpu | 1B/2N | >900 s (row cap) | - | 0 |
| 1e6 | D | away | cuda | 1P/2N | 10.90 [10.90, 10.90] | 1960 | 376531968 |
| 1e6 | D | away | cpu | 1P/2N | 72.68 [72.68, 72.68] | 1960 | 0 |
All 14 attempted `I`/multiplicative rows blocked with `ValueError: I requires symmetric float64 B matching F` (frozen call omits `B`).
CPU/CUDA speed ratios (median [min, max]): D/mult 2.39x (1e4), 3.23x (1e5), 5.10x (1e6, n=1); A/mult 9.03x (1e4), >11x at 1e5 (all CPU hit 900s); D/away 0.97x (1e4), 2.13x (1e5), 6.67x (1e6, n=1).
Agreement max `|cert_cuda - cert_cpu|`: 3.33e-16 (multiplicative), 3.33e-15 (away). D mult vs away max `|val_m - val_a|/|val_a|`: 3.32e-9 (1e4), 1.54e-8 (1e5), 6.33e-10 (1e6, CUDA).
Next change to try: pass `B = F.T @ F / m` for `I` in a follow-up driver and test §189 safe screening inside multiplicative D (#1338) to close the 10–14x gap to `away`.
