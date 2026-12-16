# P3/P9 Maximin Applications & Logistic Scaling with `method="interior"` (#1974)
CPU: AMD Ryzen 7 4800H (AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD) · Python 3.14.6 · PyTorch 2.15.0+cpu · threads 1 · SHA `f5eb23ea` · wall `1800.01 s`
Command: `.venv\Scripts\python.exe reports/p3-maximin-interior-apps/run.py` · fresh `maximin_certificate` PASS: apps `4/4`, scaling `11/11`

| Case | Crit | Old ratio | Old reason | Old s | New ratio | New reason | New s | Iters |
|---|---|---:|---|---:|---:|---|---:|---:|
| mm | D | 0.999485 | max_iter | 53.83 | 1.000000 | certified | 0.07 | 10 |
| mm | A | 0.997881 | max_iter | 58.77 | 1.000000 | certified | 0.09 | 9 |
| emax | D | 0.997363 | max_iter | 52.00 | 0.999999 | certified | 0.08 | 12 |
| emax | A | 0.994528 | max_iter | 57.37 | 1.000000 | certified | 0.14 | 14 |
certified: old 0/4, new 4/4

| K | m | Seed | Old ratio | Old reason | Old s | New ratio | New reason | New s | Iters |
|---:|---:|---:|---:|---|---:|---:|---|---:|---:|
| 2 | 100 | 0 | 0.997588 | max_iter | 36.28 | 1.000000 | certified | 0.19 | 8 |
| 2 | 100 | 1 | 0.999992 | max_iter | 66.09 | 0.999997 | numerical | 27.34 | 177 |
| 2 | 100 | 2 | 0.999999 | certified | 27.83 | 1.000000 | certified | 4.16 | 8 |
| 2 | 1000 | 0 | 0.998003 | max_iter | 48.81 | 0.999999 | certified | 12.27 | 9 |
| 2 | 1000 | 1 | 0.999973 | max_iter | 81.94 | 0.999997 | max_iter | 52.60 | 200 |
| 2 | 1000 | 2 | 0.999951 | max_iter | 122.85 | 0.999994 | max_iter | 95.93 | 200 |
| 8 | 100 | 0 | 0.998402 | max_iter | 78.09 | 1.000000 | certified | 14.48 | 11 |
| 8 | 100 | 1 | 0.997468 | max_iter | 79.23 | 1.000000 | certified | 15.73 | 10 |
| 8 | 100 | 2 | 0.997844 | max_iter | 67.63 | 1.000000 | certified | 5.70 | 8 |
| 8 | 1000 | 0 | 0.997296 | max_iter | 254.71 | 0.999995 | max_iter | 190.49 | 200 |
| 8 | 1000 | 1 | — | 1800s total CPU budget exhausted | — | 0.999999 | max_iter | 245.27 | 200 |
| 8 | 1000 | 2 | — | 1800s total CPU budget exhausted | — | — | 1800s cap | — | — |
| 32 | 100 | 0 | — | 1800s total CPU budget exhausted | — | — | 1800s cap | — | — |
| 32 | 100 | 1 | — | 1800s total CPU budget exhausted | — | — | 1800s cap | — | — |
| 32 | 100 | 2 | — | 1800s total CPU budget exhausted | — | — | 1800s cap | — | — |
| 32 | 1000 | 0 | — | 1800s total CPU budget exhausted | — | — | 1800s cap | — | — |
| 32 | 1000 | 1 | — | 1800s total CPU budget exhausted | — | — | 1800s cap | — | — |
| 32 | 1000 | 2 | — | 1800s total CPU budget exhausted | — | — | 1800s cap | — | — |
certified: old 1/18, new 6/18
