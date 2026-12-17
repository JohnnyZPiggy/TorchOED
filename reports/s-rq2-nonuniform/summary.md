# Phase S RQ2 / P16: Nonuniform-Prior Regret Sweep (Issue #2085)

- **CPU:** AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD (1 thread)
- **Python / PyTorch:** 3.14.6 / 2.15.0+cpu
- **Library SHA (PR #2080 head):** `b71b4393cf1ab28b1d9eb85c7ee3d33f5fff4c62`
- **Families:** 61 (family 0 = §290 (a), plus 60 random families)
- **Wall time:** 210.02 s

## Per-prior results

| p | cells | min r | 1% quantile | median r | frac r < 0.99 | median cert/r | guarantee | max global_gap |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e-05 | 305 | 0.261980 | 0.342746 | 1.000000 | 0.1279 | 0.485839 | 0.047410 | 6.247e-05 |
| 0.0001 | 305 | 0.288080 | 0.394032 | 1.000000 | 0.1213 | 0.539116 | 0.060283 | 5.225e-04 |
| 0.001 | 305 | 0.332969 | 0.477526 | 1.000000 | 0.0984 | 0.679391 | 0.081862 | 4.306e-03 |
| 0.01 | 305 | 0.421111 | 0.629809 | 1.000000 | 0.0787 | 0.862339 | 0.123231 | 3.084e-02 |
| 0.1 | 305 | 0.629723 | 0.922416 | 1.000000 | 0.0328 | 0.966209 | 0.219379 | 1.937e-01 |
| 0.3 | 305 | 0.846622 | 0.960155 | 1.000000 | 0.0164 | 0.981385 | 0.314099 | 3.909e-01 |
| 0.5 | 305 | 0.979708 | 1.000000 | 1.000000 | 0.0033 | 0.983524 | 0.379106 | 4.577e-01 |

## Worst cell

- **Family:** 28 (`rand_28`, T=2, d=1)
- **λ:** `[[10.783051454817663], [0.0880697238922698]]`
- **N:** 1, **p:** 1e-05
- **n_L:** `[0, 1]`, **n*:** `[1, 0]`
- **r = I(n_L) / I*:** 0.261980 (certificate 0.051182, guarantee 0.047410)

## Predictions

- **P1:** HIT
- **P2:** HIT
- **P3:** HIT
- **P4:** MISS
- **P5:** HIT

## Notes

All three proved certificate inequalities (P1–P3) hold across every evaluated cell. Open hypothesis P4 (min r >= 0.40 for every p) is a MISS with worst-case ratio 0.261980 at p = 1e-05, N = 1. Open hypothesis P5 (median r >= 0.99 for every p >= 0.1) is a HIT.
