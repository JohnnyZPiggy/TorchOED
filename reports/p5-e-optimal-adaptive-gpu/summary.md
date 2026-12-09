# #1341 `e_optimal_design` adaptive vs extragradient CPU/CUDA to N=10^6 (T4): 10P / 5B / 9N
Library `3f838fa2` | driver `9bc9196d` (blob `f7959a47`) | GPU: Tesla T4 (15360 MiB), cap `[7, 5]`, driver `580.82.07`
Python 3.13.16 | torch 2.14.1+cu130 | CUDA 13.0 | CPU: Intel Xeon @ 2.00GHz, 2 threads | float64, `tol=1e-3`, `max_iter=20000`

| Inst | N | Method | Dev | Status | Iter | Sec | Eff bound | Peak GPU MB |
|---|---:|---|---|---|---:|---:|---:|---:|
| Q | 10001 | adaptive | cuda | PASS | 5454 | 29.985 | 0.999000 | 9.34 |
| Q | 10001 | extragradient | cuda | PASS | 20000 | 67.835 | 0.985112 | 9.26 |
| Q | 100001 | adaptive | cuda | PASS | 13813 | 263.910 | 0.999000 | 19.70 |
| Q | 100001 | extragradient | cuda | PASS | 20000 | 270.642 | 0.962276 | 18.86 |
| Q | 1000001 | adaptive / extragradient | cuda | 2 BLOCKED | — | >900 | — | — |
| R | 10000 | adaptive | cuda | PASS | 3761 | 24.211 | 0.999000 | 11.65 |
| R | 10000 | extragradient | cuda | PASS | 20000 | 84.813 | 0.998296 | 10.80 |
| R | 100000 | adaptive | cuda | PASS | 9821 | 222.284 | 0.999000 | 35.68 |
| R | 100000 | extragradient | cuda | PASS | 20000 | 324.626 | 0.995909 | 34.83 |
| R | 1000000 | adaptive / extragradient | cuda | 2 BLOCKED | — | >900 | — | — |
| Q | 10001 | adaptive | cpu | PASS | 5454 | 33.410 | 0.999000 | — |
| Q | 10001 | extragradient | cpu | PASS | 20000 | 81.237 | 0.985112 | — |
| Q | 100001 | adaptive | cpu | BLOCKED | — | 5400s cap | — | — |
| Rest | — | CPU (9 rows: Q 1e5 extrag, Q 1e6, R 1e4–1e6) | cpu | 9 NOT_RUN | — | — | — | — |

- Extragradient/adaptive ratios (CUDA): Q 1e4 `3.67x` it / `2.26x` s; Q 1e5 `1.45x` it / `1.03x` s; R 1e4 `5.32x` it / `3.50x` s; R 1e5 `2.04x` it / `1.46x` s. Adaptive certifies `0.999` on all 4; extragradient hits `20000` on all 4.
- CPU/CUDA speed (Q 1e4): `1.11x` (adaptive), `1.20x` (extragradient). Max `|eb_cuda - eb_cpu|`: `6.66e-16` (adaptive), `3.44e-15` (extragradient).
- Results SHA-256 (`89167087` pushed before stop): `665255a66d68e1612f74ac1a17a86b35eecb1e18f10c86835f4faebb575987fa` (15697 B); readback: 0 sessions, 0 active assignments.
- CU: task `1.80` displayed / `2.06` conservative (cap 30); December `94.52` displayed / `99.85` conservative of 200 (hard 185); balance `200.37 CU`.
- Next change to try: test `method="entropic"` (once #1277 merges) and `screen_e` (§190) inside `e_optimal_design` to cut `N=10^6` active set below T4's 900 s FP64 cap (or run on A100/H100).
