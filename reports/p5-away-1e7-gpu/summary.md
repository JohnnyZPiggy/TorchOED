# P5 Away-Step `approximate_design` D/A/I to `m = 10^7` on NVIDIA L4 (#1394)

## Run metadata
- **Library pin (`main` at CLAIM):** `86278bcf618b0f0694b4bb52ab81a4bd4ea1515b`
- **Frozen driver commit:** `65f848b9fe18bf80869ef7d1fea72b5b77b53e4e` (`reports/p5-away-1e7-gpu/bench.py`)
- **`results.json` SHA-256 (byte-identical to last Colab download before VM reclaim):** `195b9dc93f2a5cc9977209a88561ee0e3596ff1d421502b3cbb1b9c3716cb01c` (`10952` bytes)
- **Hardware:** `NVIDIA L4` (`23034 MiB`, driver `580.82.07`, CUDA `13.0`), `Intel(R) Xeon(R) CPU @ 2.20GHz` (`12` threads)
- **Software:** Python `3.13.18`, PyTorch `2.14.1+cu130`
- **Compute units:** `195.81 -> 192.71 CU` (`3.10 CU` used; budget `<= 30 CU`); `0` active assignments confirmed at end.
- **Outcome:** **16/21 PASS**, **1 interrupted by Colab VM reclaim** (`m = 10^7, seed = 1, A, cuda`, recorded as `RUNNING` in the last snapshot downloaded at `04:22 UTC` ~5 min before reclaim), **4 NOT_RUN** (`m = 10^7` seed 1 I; seed 2 D/A/I).

## Same-host CPU vs CUDA at `m = 10^6` (seed 0, `p = 10`, `tol = 1e-6`)
| Criterion | CPU (s) | CUDA (s) | CPU/CUDA | Iterations (CPU / CUDA) | `|Δ eff_bound|` | Rel `|Δ value|` | Peak GPU (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| D | 19.878 | 6.828 | 2.91× | 1960 / 1960 | 1.22e-15 | 1.02e-15 | 368.5 |
| A | 297.685 | 33.608 | 8.86× | 4212 / 4212 | 6.66e-15 | 6.71e-15 | 536.5 |
| I | 306.022 | 34.221 | 8.94× | 4297 / 4297 | 2.11e-15 | 6.88e-15 | 536.5 |

## CUDA seed summary (`p = 10`, `tol = 1e-6`, `max_iter = 200_000`)
| `m` | Criterion | Seeds PASS | Median s `[min, max]` | Median iters `[min, max]` | Min `eff_bound` | Peak GPU (MB) |
|---:|---|---:|---|---|---:|---:|
| `10^6` | D | 3/3 | 6.83 `[4.80, 7.60]` | 1960 `[1506, 2391]` | 0.99999901 | 368.5 |
| `10^6` | A | 3/3 | 33.61 `[21.76, 79.08]` | 4212 `[2724, 9958]` | 0.99999901 | 536.5 |
| `10^6` | I | 3/3 | 34.22 `[25.56, 81.20]` | 4297 `[3211, 10229]` | 0.99999901 | 536.5 |
| `10^7` | D | 2/3 | 126.66 `[89.87, 163.44]` | 4314 `[3058, 5570]` | 0.99999900 | 3608.5 |
| `10^7` | A | 1/3 | 935.55 `[935.55, 935.55]` | 12037 `[12037, 12037]` | 0.99999905 | 5288.5 |
| `10^7` | I | 1/3 | 944.59 `[944.59, 944.59]` | 12104 `[12104, 12104]` | 0.99999905 | 5288.5 |

## Key findings & next change to try
1. **Bit-level CPU/CUDA parity at `m = 10^6`:** All three criteria (`D`, `A`, `I`) take identical iteration counts on CPU and CUDA, with `|Δ eff_bound| <= 6.66e-15` and `rel |Δ value| <= 6.88e-15`; L4 CUDA is `2.91×` faster for `D` and `8.86×–8.94×` faster for `A`/`I`.
2. **`m = 10^7` away-step scales cleanly in memory (`3.61 GB` D, `5.29 GB` A/I) and certifies `>= 0.999999`**, but A/I require `~12,000` iterations (`~940 s` each on L4), so 3 seeds of `m = 10^7` A+I exceed a ~70-minute Colab L4 session window.
3. **Next change to try:** Combine §189 safe candidate screening (`screen_d` / A/I screening) with away-step Frank–Wolfe so the `O(m p)` sensitivity refresh shrinks from `10^7` to `< 10^5` active rows after the first few hundred iterations, cutting `m = 10^7` A/I wall time by an order of magnitude (and/or run remaining `m = 10^7` seeds 1–2 on A100 when available).
