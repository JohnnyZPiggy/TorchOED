# P8 `sensor_placement` CPU vs CUDA at `n = 10^6`, `m <= 2000` + Dense Small Check on NVIDIA L4 (#1417)

## Run metadata
- **Library pin (`main` at CLAIM):** `bd91273f9760b095f83f4c2d02be9c08e2e1fde9`
- **Frozen driver commit:** `18dedba6f3851efd999e3b797baf5785c08a60b3` (`reports/p8-sensor-gpu/bench.py`)
- **`results.json` SHA-256 (verified before `colab stop`):** `a1f092df265200ca44c0cdbbe011ff402d150e116b85e801e9edbd586cb3e210` (`6846` bytes)
- **Hardware:** `NVIDIA L4` (`23034 MiB`, driver `580.82.07`, CUDA `13.0`), `Intel(R) Xeon(R) CPU @ 2.20GHz` (`12` threads)
- **Software:** Python `3.13.18`, PyTorch `2.14.1+cu130`
- **Compute units:** `192.71 -> 192.10 CU` (`0.61 CU` used; budget `<= 20 CU`); `0` active assignments confirmed after `colab stop`.
- **Outcome:** **10/10 PASS** (`1/1` dense small check + `9/9` `n = 10^6` rows, including `m = 2000` CPU; `0` BLOCKED, `0` NOT_RUN; total science time `987.0 s`).
- **K-sharing scheme:** Each CUDA row forms `K = sum_c G_c G_c^T` in `50_000`-column chunks on CUDA (`torch.Generator(device='cuda').manual_seed(seed)`). Each CPU row separately times `50_000`-column chunked `K` formation on CPU (`torch.Generator(device='cpu').manual_seed(seed)`) for `k_form_seconds`, then solves on `K_cuda.cpu()` (bitwise-shared `K`) so CPU/CUDA solver agreement is measured on the exact same `K`.

## Dense small check (`n = 4000, m = 200, k = 20, seed = 0`, CUDA float64)
- `sensor_placement` (`tol = 1e-6, max_iter = 20_000`): `469` iterations, `reason = "certified"`, `k_form = 0.227 s`, `solve = 1.356 s`, `peak = 399.2 MB`.
- Small-side `value = 19.08106821638058` vs dense `4000 x 4000` `log det(I_n + G^T D_w G) = 19.08106821638053`: `|Δ| = 4.97e-14`, **relative difference `2.61e-15`** (`<= 1e-8` PASS).
- Certificate `value + gap = 19.08106921` (`gap = 9.917e-7`) vs `100` seeded random top-`k` indicator vectors: `max Psi = 13.982253` (margin `5.099`, **`0/100` violations**).

## `n = 10^6` rows (`k = m / 10`, `sigma = 1`, `tol = 1e-6`, `max_iter = 20_000`, float64)
| `m` | `k` | Seed | Device | `K` form (s) | Solve (s) | Iters | `value` | `gap` | Reason | Peak GPU (MB) |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---:|
| 500 | 50 | 0 | cuda | 1.398 | 4.342 | 1093 | 47.652859 | 9.851e-07 | certified | 410.5 |
| 500 | 50 | 0 | cpu | 18.070 | 3.502 | 1093 | 47.652859 | 9.851e-07 | certified | — |
| 500 | 50 | 1 | cuda | 1.398 | 3.523 | 881 | 47.649242 | 9.973e-07 | certified | 410.5 |
| 1000 | 100 | 0 | cuda | 5.343 | 26.738 | 2520 | 95.305575 | 9.943e-07 | certified | 817.6 |
| 1000 | 100 | 0 | cpu | 39.060 | 37.017 | 2520 | 95.305575 | 9.943e-07 | certified | — |
| 1000 | 100 | 1 | cuda | 5.341 | 24.039 | 2274 | 95.306088 | 9.999e-07 | certified | 817.6 |
| 2000 | 200 | 0 | cuda | 20.758 | 173.988 | 4312 | 190.606011 | 9.988e-07 | certified | 1640.5 |
| 2000 | 200 | 1 | cuda | 20.757 | 197.133 | 4880 | 190.600716 | 9.981e-07 | certified | 1640.5 |
| 2000 | 200 | 0 | cpu | 88.534 | 310.162 | 4312 | 190.606011 | 9.988e-07 | certified | — |

## Same-host CPU vs CUDA agreement (seed 0, bitwise-shared `K`)
| `m` | `|Δ value|` | Rel `|Δ value|` | CUDA `gap` | CPU `gap` | CPU/CUDA `K`-form | CPU/CUDA solve | CPU/CUDA total |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | `0.00e+00` | `0.00e+00` | `9.851e-07` | `9.851e-07` | 12.92× | 0.81× | 3.76× |
| 1000 | `0.00e+00` | `0.00e+00` | `9.943e-07` | `9.943e-07` | 7.31× | 1.38× | 2.37× |
| 2000 | `2.84e-14` | `1.49e-16` | `9.988e-07` | `9.988e-07` | 4.26× | 1.78× | 2.05× |

## Key findings & next change to try
1. **Exact small-side vs large-side parity:** At `n = 4000, m = 200, k = 20`, `sensor_placement` matches the dense `4000 x 4000` `slogdet` to `2.61e-15` relative error with `0/100` random top-`k` certificate violations, and every `n = 10^6` row certifies `gap <= 1e-6` within `4880` iterations and `<= 1.64 GB` peak GPU memory.
2. **CPU/CUDA scaling:** Chunked `K` formation is `4.26x–12.92x` faster on L4 CUDA than 12-thread CPU, while the `O(m^3)` per-iteration Cholesky + `solve_triangular` solve crosses over between `m = 500` (`0.81x`) and `m = 1000` (`1.38x`), reaching `1.78x` at `m = 2000` with identical iteration counts and `|Δ value| <= 2.84e-14`.
3. **Next change to try:** Maintain rank-2 Cholesky / inverse updates (periodic fresh Cholesky refresh every ~50 steps, analogous to `approximate_design`) inside `sensor_placement` so each pairwise mass-transfer step costs `O(m^2)` instead of `O(m^3)`, cutting `m = 2000` solve time from `174 s` to a few seconds on GPU and enabling `m >= 5000`.
