# P5 Kiefer Φ_q: `multiplicative` vs `away` vs `warm` (#1975)
CPU: AMD Ryzen 7 4800H (AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD) · Python 3.14.6 · PyTorch 2.15.0+cpu · threads 1 · SHA `f5eb23ea` · wall `428.87 s`
Command: `.venv\Scripts\python.exe reports/p5-kiefer-methods/run.py` · Cell: `tol? sec/iter/supp/bound/eff`
| Pair | tol | `multiplicative` | `away` | `warm` (`away` → `mult`) |
|---|---:|---|---|---|
| K1 q=-1 | 1e-06 | Y 28.85s/93435i/12s/0.999999/0.999999 | Y 46.52s/22108i/4s/0.999999/1.000000 | ERROR (ValueError) |
| K1 q=-1 | 1e-08 | N 31.04s/100000i/12s/0.999999/1.000000 | Y 46.63s/22115i/4s/1.000000/1.000000 | ERROR (ValueError) |
| K1 q=-2 | 1e-06 | N 31.13s/100000i/12s/0.999998/0.999998 | Y 28.87s/14122i/4s/0.999999/1.000000 | ERROR (ValueError) |
| K1 q=-2 | 1e-08 | N 31.28s/100000i/12s/0.999998/0.999998 | Y 28.97s/14128i/4s/1.000000/1.000000 | ERROR (ValueError) |
| K2 q=-1 | 1e-06 | Y 0.54s/1712i/25s/0.999999/1.000000 | Y 0.87s/695i/9s/0.999999/1.000000 | ERROR (ValueError) |
| K2 q=-1 | 1e-08 | Y 0.77s/2443i/21s/1.000000/1.000000 | Y 0.89s/714i/9s/1.000000/1.000000 | ERROR (ValueError) |
| K3 q=-2 | 1e-06 | N 29.27s/100000i/7s/0.999993/0.999997 | Y 7.29s/4178i/3s/0.999999/1.000000 | ERROR (ValueError) |
| K3 q=-2 | 1e-08 | N 29.33s/100000i/7s/0.999993/0.999997 | Y 7.29s/4183i/3s/1.000000/1.000000 | ERROR (ValueError) |
| K4 q=-0.5 | 1e-06 | Y 0.44s/862i/16s/0.999999/1.000000 | Y 2.38s/2373i/12s/0.999999/1.000000 | ERROR (ValueError) |
| K4 q=-0.5 | 1e-08 | Y 0.73s/1419i/14s/1.000000/1.000000 | Y 2.76s/2567i/12s/1.000000/1.000000 | ERROR (ValueError) |
| K4 q=-1 | 1e-06 | Y 1.78s/3542i/14s/0.999999/1.000000 | Y 2.57s/2433i/13s/0.999999/1.000000 | ERROR (ValueError) |
| K4 q=-1 | 1e-08 | Y 3.17s/6343i/14s/1.000000/1.000000 | Y 3.02s/2677i/13s/1.000000/1.000000 | ERROR (ValueError) |
| K4 q=-3 | 1e-06 | Y 2.70s/5142i/15s/0.999999/1.000000 | Y 3.19s/2679i/14s/0.999999/1.000000 | ERROR (ValueError) |
| K4 q=-3 | 1e-08 | Y 4.20s/8197i/15s/1.000000/1.000000 | Y 3.74s/2951i/14s/1.000000/1.000000 | ERROR (ValueError) |
- `multiplicative`: reached tol in 9/14 calls, median seconds 3.688 s
- `away`: reached tol in 14/14 calls, median seconds 3.464 s
- `warm`: reached tol in 0/14 calls, median seconds N/A (all 14 raise `ValueError: initial_weights must be a float64 probability vector strictly positive on nonzero rows`, because `away` drops inactive support points to exact `0.0`).
- `away` reaches tol in every call where `multiplicative` does: **yes** (9/9); median `away`/`multiplicative` time ratio: `1.174×`.
