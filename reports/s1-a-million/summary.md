# Phase S S1 / RQ3: A-Optimal Designs at m = 10^6 (S1-A3) (#2103)

- **CPU:** AMD Ryzen 7 4800H with Radeon Graphics (16 logical cores; 1 thread)
- **OS:** Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39
- **Python / PyTorch:** 3.13.16 / 2.15.0+cpu
- **Library SHA:** `d0ffe5b9fc06263e8b3727c6f867eeecdc86f2bc`
- **S1-A3 F SHA-256:** `c0f1d58a3f256ed85c3c0ae05ad0f9f080a67e67493a91c3269506b451ad14a3`
- **Total wall time:** 2962.38 s (exceeded the 30 min CPU budget because the Issue protocol's 6 × 300 s + 3 × 300 s caps allowed it — specification fault)

## Configuration Results (criterion A, tol = 1e-6, cap = 300 s)

| Config | Wall (s) | Iterations | `efficiency_bound` | PASS | Reason | Peak RSS (MB) |
|---|---:|---:|---:|---|---|---:|
| `pairwise` | 300.00 | — | — | FAIL | CAP | — |
| `away_screen10` | 63.91 | 6401 | 0.99999908 | PASS | CONVERGED | 821.9 |
| `multiplicative_screen10` | 65.12 | 25457 | 0.99999900 | PASS | CONVERGED | 693.9 |
| `multiplicative_screen10_f32` | 0.15 | — | — | FAIL | ValueError: float32 Gram requires multiplicative or away D, or multiplicative A, 2D F, B is None and no screening | 400.2 |
| `mirror_screen10` | 300.00 | — | — | FAIL | CAP | — |
| `pdhg` | 300.00 | — | — | FAIL | CAP | — |

Note: `multiplicative_screen10_f32` is invalid by construction (`gram="float32"` excludes screening, as the `ValueError` states) — a specification error in the Issue, not a run failure; the `CAP` rows (`pairwise`, `mirror_screen10`, `pdhg`) include process start-up and `F` generation in the 300 s cap.

## Convergence Curves (200-iter warm-start chunks, cap 300 s)

Note: each curve subprocess is killed after 300 s of process wall time (including `F` generation, hashing, and every chunk's setup), while `Cum. s` sums only the solver calls (ending at 70–82 s well before `1 - 1e-6`), and each warm-started chunk restarts solver setup (first chunk 46–70 s for 200 iterations vs. 6401 `away` iterations in 63.91 s in one call).

### `pairwise` (projection to `1 - 1e-6`: not meaningful (chunk restarts; see note))

| Cum. s | Iterations | `efficiency_bound` | Support size |
|---:|---:|---:|---:|
| 69.98 | 200 | 0.97520569 | 45 |

### `away_screen10` (projection to `1 - 1e-6`: not meaningful (chunk restarts; see note))

| Cum. s | Iterations | `efficiency_bound` | Support size |
|---:|---:|---:|---:|
| 55.78 | 200 | 0.96982616 | 49 |
| 75.15 | 400 | 0.98638781 | 51 |
| 81.62 | 600 | 0.99420855 | 45 |

### `multiplicative_screen10` (projection to `1 - 1e-6`: not meaningful (chunk restarts; see note))

| Cum. s | Iterations | `efficiency_bound` | Support size |
|---:|---:|---:|---:|
| 46.15 | 200 | 0.99486871 | 748 |
| 51.98 | 400 | 0.99676826 | 197 |
| 57.66 | 600 | 0.99856348 | 117 |
| 63.21 | 800 | 0.99948939 | 89 |
| 68.85 | 1000 | 0.99966082 | 79 |
| 74.45 | 1200 | 0.99966690 | 72 |

## Per-Iteration Split (`pairwise`, 200 iters after 50-iter warm-up)

- **Timer method:** `time.perf_counter` (`torch.profiler` exceeded 300 s / >30% overhead)
- **Total (200 iters):** 29.621 s

| Phase | Time (s) | Share (%) |
|---|---:|---:|
| Sensitivity scan | 29.586 | 99.88% |
| Line search | 0.008 | 0.03% |
| Weight & Gram update | 0.027 | 0.09% |

## Summary

Certified within 300 s: `away_screen10` (63.91 s), `multiplicative_screen10` (65.12 s). Curve extrapolations are not meaningful due to per-chunk solver restarts (see note under Convergence Curves).
