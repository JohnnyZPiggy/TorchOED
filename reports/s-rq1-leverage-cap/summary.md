# Phase S RQ1 — Leverage-Capped `logdet_cap` vs Raw `logdet` on 4 Datasets (#2297)

Library `9531250d2cfd`; AMD Ryzen 7 4800H with Radeon Graphics (4 threads), Python 3.14.6, torch 2.15.0+cpu; wall 660.3 s / CPU 2315.1 s; `..\.sae-p14-w87\venv\Scripts\python.exe benchmarks/p14/rq1_leverage_cap.py`.
Model `HuggingFaceTB/SmolLM2-135M@93efa2f097d5`; cached features only (no new extraction); fixed 10 % leverage cap (`q = 0.9`, not tuned): drop top 10 % of pool rows by leverage on `X_svd`, then run unchanged `torchoed.select_subset(..., k, ridge=1.0, criterion="D")`. Probe training and D1–D4 use raw standardized features `z_pool`.

## BANKING77 (`alpha = 0.0001`, kept 8102/9003, max repro diff `0.00e+00`)

| Selector | k | Held-out acc | D1 coverage | D2 TV | D3 norm ratio | D4 lev ratio |
|---|---:|---:|---:|---:|---:|---:|
| random (5 seeds) | 500 | 0.4998 ± 0.0053 | 0.995 | 0.149 | 1.01 | 1.01 |
| logdet | 500 | 0.1679 | 0.896 | 0.330 | 1.90 | 4.42 |
| logdet_cap | 500 | 0.3120 | 0.987 | 0.210 | 1.47 | 2.30 |
| diversity | 500 | 0.0919 | 0.909 | 0.316 | 1.85 | 4.74 |
| random (5 seeds) | 2000 | 0.7242 ± 0.0031 | 1.000 | 0.064 | 1.00 | 1.00 |
| logdet | 2000 | 0.5240 | 1.000 | 0.210 | 1.56 | 2.75 |
| logdet_cap | 2000 | 0.6334 | 1.000 | 0.156 | 1.22 | 1.42 |
| diversity | 2000 | 0.5948 | 1.000 | 0.183 | 1.50 | 2.71 |

## CLINC150 (`alpha = 0.0001`, kept 13500/15000, max repro diff `0.00e+00`)

| Selector | k | Held-out acc | D1 coverage | D2 TV | D3 norm ratio | D4 lev ratio |
|---|---:|---:|---:|---:|---:|---:|
| random (5 seeds) | 500 | 0.4762 ± 0.0056 | 0.961 | 0.224 | 1.01 | 1.02 |
| logdet | 500 | 0.3416 | 0.847 | 0.308 | 1.38 | 2.21 |
| logdet_cap | 500 | 0.3967 | 0.920 | 0.279 | 1.22 | 1.53 |
| diversity | 500 | 0.3344 | 0.927 | 0.284 | 1.35 | 2.68 |
| random (5 seeds) | 2000 | 0.7302 ± 0.0025 | 1.000 | 0.103 | 1.00 | 1.01 |
| logdet | 2000 | 0.5731 | 0.993 | 0.241 | 1.29 | 1.78 |
| logdet_cap | 2000 | 0.6302 | 1.000 | 0.189 | 1.17 | 1.40 |
| diversity | 2000 | 0.6691 | 1.000 | 0.190 | 1.19 | 1.89 |

## DBpedia-14 (`alpha = 0.1`, kept 13500/15000, max repro diff `0.00e+00`)

| Selector | k | Held-out acc | D1 coverage | D2 TV | D3 norm ratio | D4 lev ratio |
|---|---:|---:|---:|---:|---:|---:|
| random (5 seeds) | 500 | 0.7125 ± 0.0035 | 1.000 | 0.068 | 1.00 | 1.00 |
| logdet | 500 | 0.6624 | 1.000 | 0.098 | 1.26 | 1.72 |
| logdet_cap | 500 | 0.6944 | 1.000 | 0.057 | 1.16 | 1.42 |
| diversity | 500 | 0.6147 | 1.000 | 0.143 | 1.44 | 3.20 |
| random (5 seeds) | 2000 | 0.7702 ± 0.0013 | 1.000 | 0.032 | 1.00 | 1.00 |
| logdet | 2000 | 0.7362 | 1.000 | 0.070 | 1.21 | 1.59 |
| logdet_cap | 2000 | 0.7489 | 1.000 | 0.042 | 1.14 | 1.39 |
| diversity | 2000 | 0.7407 | 1.000 | 0.092 | 1.26 | 2.26 |

## LEDGAR (`alpha = 0.01`, kept 13500/15000, max repro diff `0.00e+00`)

| Selector | k | Held-out acc | D1 coverage | D2 TV | D3 norm ratio | D4 lev ratio |
|---|---:|---:|---:|---:|---:|---:|
| random (5 seeds) | 500 | 0.3089 ± 0.0059 | 0.916 | 0.163 | 1.00 | 0.99 |
| logdet | 500 | 0.2096 | 0.910 | 0.236 | 1.45 | 2.43 |
| logdet_cap | 500 | 0.2360 | 0.910 | 0.217 | 1.20 | 1.57 |
| diversity | 500 | 0.1993 | 0.910 | 0.244 | 1.54 | 3.49 |
| random (5 seeds) | 2000 | 0.4416 ± 0.0019 | 0.992 | 0.072 | 1.00 | 0.99 |
| logdet | 2000 | 0.3593 | 0.990 | 0.155 | 1.32 | 1.95 |
| logdet_cap | 2000 | 0.3660 | 0.990 | 0.139 | 1.14 | 1.39 |
| diversity | 2000 | 0.3667 | 1.000 | 0.145 | 1.24 | 2.06 |

## Pre-registered predictions (`PREDICTIONS.md`)

- **P1** (≥ 5/8 cells `logdet_cap ≥ random mean − 2 pp`): **MISS** (1/8).
- **P2** (8/8 cells `logdet_cap > logdet`): **HIT** (8/8).
- **P3** (8/8 cells `logdet_cap` D4 < `logdet` D4): **HIT** (8/8).

All diagnostic–accuracy relationships reported here are observational and **associated with** selection behaviour on this single frozen backbone.
