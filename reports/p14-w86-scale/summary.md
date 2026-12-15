# P14 W86 Scaling & Sketch Distortion Benchmark (§258 (f), §263)

- **Command:** `.venv\Scripts\python.exe reports/p14-w86-scale/run.py` (wall time `41.90 s`, peak RSS `1914.1 MB`)
- **Environment:** AMD Ryzen 7 4800H (`AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, 8 torch threads), Windows-11-10.0.26300-SP0, Python `3.14.6`, PyTorch `2.15.0+cpu`, commit `ebb73c1` (base `main` `59cede7f`).

## 1. Synthetic Scaling (`d = 64`, `ridge = 1.0`, `k = 100`, float64, seed 86)

| `m` | Method | Wall (s) | Evaluations | Objective | Upper | Gap | Rel. Gap | `lazy == plain` | Peak RSS (MB) |
|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| 10,000 | plain | 0.1094 | 995,050 | 302.458247 | 378.903538 | 76.445291 | 0.201754 | — | 243.7 |
| 10,000 | lazy | 0.1588 | 59,408 | 302.458247 | 378.903538 | 76.445291 | 0.201754 | True | 244.1 |
| 10,000 | stochastic (`η=0.1`) | 0.0451 | 23,100 | 298.615404 | 381.857996 | 83.242592 | 0.217994 | — | 244.4 |
| 100,000 | plain | 0.8783 | 9,995,050 | 311.055296 | 385.956196 | 74.900901 | 0.194066 | — | 420.1 |
| 100,000 | lazy | 1.3929 | 461,472 | 311.055296 | 385.956196 | 74.900901 | 0.194066 | True | 422.0 |
| 100,000 | stochastic (`η=0.1`) | 0.2993 | 230,300 | 307.944656 | 388.875788 | 80.931132 | 0.208116 | — | 422.0 |
| 1,000,000 | plain | 9.5752 | 99,995,050 | 317.155125 | 391.511995 | 74.356870 | 0.189922 | — | 1756.2 |
| 1,000,000 | lazy | 17.0782 | 4,126,208 | 317.155125 | 391.511995 | 74.356870 | 0.189922 | True | 1912.8 |
| 1,000,000 | stochastic (`η=0.1`) | 4.6754 | 2,302,600 | 313.181553 | 395.102711 | 81.921158 | 0.207341 | — | 1914.1 |

Batched lazy greedy matches `plain` identically at all three sizes and cuts marginal evaluations by `24.2×` at `m = 10⁶` (`4.13M` vs `100.0M`), but is slower in wall time than `plain` (`17.08 s` vs `9.58 s`) and `stochastic` (`4.68 s`) on this dense synthetic Gaussian matrix because `plain` uses contiguous rank-1 updates while lazy gathers non-contiguous row batches.

## 2. Gaussian Sketch Distortion on Frozen W87 Pool Features (`m = 9003`, `D = 576`, `rank(G) = 576`, seed 0)

| `r` | `k` | `ε` (§258 (f)) | §258 (f) Bounds | `f_true(S)` | `f_sketch(S)` | `|f_sketch - f_true|` | Rel. Diff |
|---:|---:|---:|---|---:|---:|---:|---:|
| 16 | 200 | 46.130306 | void (`ε ≥ 1`) | 1077.208180 | 154.651464 | 922.556716 | 0.856433 |
| 16 | 2000 | 46.130306 | void (`ε ≥ 1`) | 3231.849070 | 181.940579 | 3049.908492 | 0.943704 |
| 64 | 200 | 15.072815 | void (`ε ≥ 1`) | 1140.851669 | 475.681496 | 665.170173 | 0.583047 |
| 64 | 2000 | 15.072815 | void (`ε ≥ 1`) | 3280.618134 | 591.462610 | 2689.155525 | 0.819710 |
| 128 | 200 | 8.822447 | void (`ε ≥ 1`) | 1154.740300 | 786.076521 | 368.663779 | 0.319261 |
| 128 | 2000 | 8.822447 | void (`ε ≥ 1`) | 3289.809700 | 1041.322099 | 2248.487601 | 0.683470 |

Because the frozen W87 pool feature matrix has full rank `576 > r` for all tested sketch dimensions `r ∈ {16, 64, 128}`, `UᵀΠᵀΠU` has zero eigenvalues and `ε ≥ 1` in every case (`8.82` to `46.13`), making the §258 (f) subspace-embedding distortion bounds void while `f_sketch(S)` underestimates `f_true(S)` by `31.9%`–`94.4%`.
