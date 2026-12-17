# P16 W95 / RQ2: §300 Posterior-Robust Two-Stage Rate Allocation vs MAP Plug-In (#2101)

- **CPU:** AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD (AMD Ryzen 7 4800H; 8 worker processes, `torch.set_num_threads(1)` per worker)
- **Python / PyTorch:** 3.14.6 / 2.15.0+cpu
- **Library SHA:** `ef7f5f6d2049654ee02dc4838f3f15e9177b543b`
- **Seeds:** `0–99` (100 paired seeds; worker-invariance verified on seeds `0–1`, 1 vs 2 workers identical across all 4 cases)
- **Wall time:** `644.975 s` | **Summed per-seed CPU:** `4819.105 s`

## Results (100 paired seeds, `n1 = n // 2`, `weight_draws = 8`, `draws = 10_000` for tanh)

| Case | Mechanism (`n`) | Policy | True-graph mass ± SE | MAP = true | z vs random | z vs obs | z vs `rate_two_stage` | Mean log BF ± SE |
|---|---|---|---:|---:|---:|---:|---:|---:|
| P16-C1 | identity (50) | `observational` | 0.4767 ± 0.0328 | 0.54 | -0.02 | 0.00 | -0.36 | +0.10 ± 0.24 |
| P16-C1 | identity (50) | `random` | 0.4770 ± 0.0330 | 0.55 | 0.00 | +0.02 | -0.34 | +0.18 ± 0.27 |
| P16-C1 | identity (50) | `rate_oracle` | 0.4864 ± 0.0334 | 0.55 | +1.06 | +0.62 | +0.33 | +0.23 ± 0.27 |
| P16-C1 | identity (50) | `rate_two_stage` | 0.4817 ± 0.0333 | 0.55 | +0.34 | +0.36 | 0.00 | +0.17 ± 0.27 |
| P16-C1 | identity (50) | `posterior_rate_two_stage` | 0.4861 ± 0.0337 | 0.54 | +0.66 | +0.60 | +0.44 | +0.21 ± 0.27 |
| P16-C2 | identity (200) | `observational` | 0.4996 ± 0.0324 | 0.58 | -0.73 | 0.00 | +0.42 | +0.17 ± 0.29 |
| P16-C2 | identity (200) | `random` | 0.5086 ± 0.0342 | 0.55 | 0.00 | +0.73 | +1.06 | +0.24 ± 0.31 |
| P16-C2 | identity (200) | `rate_oracle` | 0.4970 ± 0.0333 | 0.56 | -1.28 | -0.22 | +0.12 | +0.15 ± 0.30 |
| P16-C2 | identity (200) | `rate_two_stage` | 0.4956 ± 0.0333 | 0.58 | -1.06 | -0.42 | 0.00 | +0.12 ± 0.30 |
| P16-C2 | identity (200) | `posterior_rate_two_stage` | 0.5008 ± 0.0337 | 0.56 | -0.64 | +0.13 | +0.96 | +0.19 ± 0.31 |
| P16-C3 | identity (100) | `observational` | 0.4773 ± 0.0323 | 0.56 | -0.69 | 0.00 | -2.76 | +0.14 ± 0.26 |
| P16-C3 | identity (100) | `random` | 0.4867 ± 0.0332 | 0.55 | 0.00 | +0.69 | -1.25 | +0.19 ± 0.27 |
| P16-C3 | identity (100) | `rate_oracle` | 0.5057 ± 0.0343 | 0.57 | +1.70 | +1.91 | -0.14 | +0.29 ± 0.28 |
| P16-C3 | identity (100) | `rate_two_stage` | 0.5080 ± 0.0340 | 0.61 | +1.25 | +2.76 | 0.00 | +0.26 ± 0.28 |
| P16-C3 | identity (100) | `posterior_rate_two_stage` | 0.4991 ± 0.0338 | 0.60 | +0.76 | +2.06 | -1.38 | +0.20 ± 0.28 |
| P16-C5 | tanh (100) | `observational` | 0.2382 ± 0.0126 | 0.28 | -1.65 | 0.00 | -0.82 | -0.62 ± 0.14 |
| P16-C5 | tanh (100) | `random` | 0.2557 ± 0.0155 | 0.31 | 0.00 | +1.65 | +0.87 | -0.61 ± 0.14 |
| P16-C5 | tanh (100) | `rate_oracle` | 0.2701 ± 0.0167 | 0.31 | +1.79 | +2.82 | +1.96 | -0.52 ± 0.15 |
| P16-C5 | tanh (100) | `rate_two_stage` | 0.2453 ± 0.0145 | 0.26 | -0.87 | +0.82 | 0.00 | -0.67 ± 0.14 |
| P16-C5 | tanh (100) | `posterior_rate_two_stage` | 0.2487 ± 0.0142 | 0.26 | -0.63 | +1.64 | +0.63 | -0.59 ± 0.14 |

**Fallback counts (balanced fallback on `ValueError` or `< 2` kept graphs):**
- `posterior_rate_two_stage`: `0` on all four cases (`0/100` each).
- `rate_two_stage`: `0` (C1, C2, C3), `4` (C5).
- `rate_oracle`: `0` (C1, C2, C3), `2` (C5).

## Predictions

- **P1: MISS** — `posterior_rate_two_stage` vs `rate_two_stage` on P16-C5 is `z = +0.63` (below `+2`).
- **P2: HIT** — `posterior_rate_two_stage` never loses to `random` by `≥ 2 SE` (`z = +0.66, -0.64, +0.76, -0.63`).
- **P3: MISS** — `posterior_rate_two_stage` vs `random` on P16-C5 is `z = -0.63` (below `+2`).

## Summary

Averaging the §300 rate over the stage-1 posterior of graphs and weights (`posterior_rate_two_stage`) eliminates all balanced fallbacks (`0/400` vs `4/100` for `rate_two_stage` on P16-C5) and edges `rate_two_stage` on P16-C1 (`+0.44`), P16-C2 (`+0.96`), and P16-C5 (`+0.63`), while trailing it on P16-C3 (`-1.38`). On tanh P16-C5, however, the gain over MAP plug-in is small (`0.2487` vs `0.2453`) and `posterior_rate_two_stage` still trails balanced `random` (`0.2557`, `z = -0.63`), so P1 and P3 miss while P2 hits.
