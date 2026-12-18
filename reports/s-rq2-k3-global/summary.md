# Phase S RQ2 / P16 / W26 G3: K = 3 regret map — §305 `global_ratio` vs §296 certificate (#2148)

- **CPU:** AMD Ryzen 7 4800H (`AMD64 Family 23 Model 96 Stepping 1`, 1 thread)
- **OS:** Windows 11 (`Windows-11-10.0.26300-SP0`)
- **Python / torch:** 3.14.6 / `2.15.0+cpu`
- **Library SHA:** `af2b56ccc66aa6de1243e244b45bcb83c225afec`
- **Wall:** 36.73 s (600 frozen cells from `reports/s-rq2-k3/results.json`, float64, no new Monte Carlo)

## Per-prior table

| p | Cells | Median `cert / r̂` | Min `cert / r̂` (worst cell) | Median `global_ratio / r̂` | Min `global_ratio / r̂` (worst cell) | Gain ≥ 0.05 | Max gain |
|---|---|---|---|---|---|---|---|
| 1e-4 | 120 | 0.2665 | 0.0714 (fam 23, T=3, d=2, N=1) | 0.3107 | 0.0962 (fam 22, T=3, d=1, N=1) | 44 | 0.3516 |
| 1e-3 | 120 | 0.3259 | 0.0920 (fam 23, T=3, d=2, N=1) | 0.3704 | 0.1223 (fam 22, T=3, d=1, N=1) | 36 | 0.3109 |
| 1e-2 | 120 | 0.4433 | 0.1308 (fam 23, T=3, d=2, N=1) | 0.4818 | 0.1730 (fam 22, T=3, d=1, N=1) | 28 | 0.2594 |
| 0.1 | 120 | 0.6222 | 0.2172 (fam 12, T=2, d=1, N=1) | 0.6324 | 0.2666 (fam 22, T=3, d=1, N=1) | 19 | 0.1890 |
| 1/3 | 120 | 0.7350 | 0.3039 (fam 22, T=3, d=1, N=1) | 0.7441 | 0.3642 (fam 22, T=3, d=1, N=1) | 18 | 0.1261 |

## Pre-registered checks (P1–P4)

- **P1 HIT:** `global_ratio >= ratio_certificate - 1e-12` in 600/600 cells (`min diff = 0.0`).
- **P2 HIT:** `global_ratio <= r̂ + 3 SE` in 600/600 cells (`max excess = -0.00194`).
- **P3 MISS:** median `global_ratio / r̂` at `p = 1e-4` is `0.3107` (< 0.35; baseline `cert / r̂ = 0.2665`).
- **P4 HIT:** 145/600 cells achieve `global_ratio - ratio_certificate >= 0.05` (max gain `0.3516` at `p = 1e-4`).

## Interpretation

§305 `global_ratio` strictly dominates §296 `ratio_certificate` across all 600 cells and closes ≥ 0.05 of the gap in 145 cells (up to +0.3516 at `p = 1e-4`), while remaining a valid lower bound on `r̂` in every cell. However, the median at `p = 1e-4` rises only from 0.2665 to 0.3107 (P3 MISS), and the worst cells (family 22, `T = 3, d = 1, N = 1`, where `r̂ = 1.0` yet `global_ratio = 0.0962` at `p = 1e-4`) remain loose. In those small-`N`, skewed-prior cells, `U*` is still dominated by the entropy cap `H(π)` and the `s`-relaxation / Chernoff factor `C_F` rather than the per-allocation bound.
