# Phase S RQ1 — Row-Normalized `logdet_unit` vs Raw `logdet` (#2285)

Library `8c31cfd92954`; AMD Ryzen 7 4800H with Radeon Graphics (4 threads), Python 3.14.6, torch 2.15.0+cpu; wall 300.3 s / CPU 1068.9 s; `..\.sae-p14-w87\venv\Scripts\python.exe benchmarks/p14/rq1_normalized.py`.
Model `HuggingFaceTB/SmolLM2-135M@93efa2f097d5`; cached features only (no new extraction); `logdet_unit` runs `torchoed.select_subset(X_svd / X_svd.norm(dim=1, keepdim=True), k, ridge=1.0, criterion="D")`, while linear probe training and D1–D4 diagnostics use raw standardized features `z_pool`.

## BANKING77 (`alpha = 0.0001`, max repro diff vs ref `0.00e+00`)

| Selector | k | Held-out acc | D1 coverage | D2 TV | D3 norm ratio | D4 lev ratio |
|---|---:|---:|---:|---:|---:|---:|
| random (5 seeds) | 500 | 0.4998 ± 0.0053 | 0.995 | 0.149 | 1.01 | 1.01 |
| logdet | 500 | 0.1679 | 0.896 | 0.330 | 1.90 | 4.42 |
| logdet_unit | 500 | 0.4510 | 0.974 | 0.194 | 1.18 | 1.77 |
| diversity | 500 | 0.0919 | 0.909 | 0.316 | 1.85 | 4.74 |
| random (5 seeds) | 2000 | 0.7242 ± 0.0031 | 1.000 | 0.064 | 1.00 | 1.00 |
| logdet | 2000 | 0.5240 | 1.000 | 0.210 | 1.56 | 2.75 |
| logdet_unit | 2000 | 0.6685 | 1.000 | 0.127 | 1.14 | 1.54 |
| diversity | 2000 | 0.5948 | 1.000 | 0.183 | 1.50 | 2.71 |

## CLINC150 (`alpha = 0.0001`, max repro diff vs ref `0.00e+00`)

| Selector | k | Held-out acc | D1 coverage | D2 TV | D3 norm ratio | D4 lev ratio |
|---|---:|---:|---:|---:|---:|---:|
| random (5 seeds) | 500 | 0.4762 ± 0.0056 | 0.961 | 0.224 | 1.01 | 1.02 |
| logdet | 500 | 0.3416 | 0.847 | 0.308 | 1.38 | 2.21 |
| logdet_unit | 500 | 0.4307 | 0.907 | 0.269 | 1.06 | 1.32 |
| diversity | 500 | 0.3344 | 0.927 | 0.284 | 1.35 | 2.68 |
| random (5 seeds) | 2000 | 0.7302 ± 0.0025 | 1.000 | 0.103 | 1.00 | 1.01 |
| logdet | 2000 | 0.5731 | 0.993 | 0.241 | 1.29 | 1.78 |
| logdet_unit | 2000 | 0.6529 | 0.987 | 0.193 | 1.05 | 1.21 |
| diversity | 2000 | 0.6691 | 1.000 | 0.190 | 1.19 | 1.89 |

## DBpedia-14 (`alpha = 0.1`, max repro diff vs ref `0.00e+00`)

| Selector | k | Held-out acc | D1 coverage | D2 TV | D3 norm ratio | D4 lev ratio |
|---|---:|---:|---:|---:|---:|---:|
| random (5 seeds) | 500 | 0.7125 ± 0.0035 | 1.000 | 0.068 | 1.00 | 1.00 |
| logdet | 500 | 0.6624 | 1.000 | 0.098 | 1.26 | 1.72 |
| logdet_unit | 500 | 0.6536 | 1.000 | 0.103 | 1.18 | 1.66 |
| diversity | 500 | 0.6147 | 1.000 | 0.143 | 1.44 | 3.20 |
| random (5 seeds) | 2000 | 0.7702 ± 0.0013 | 1.000 | 0.032 | 1.00 | 1.00 |
| logdet | 2000 | 0.7362 | 1.000 | 0.070 | 1.21 | 1.59 |
| logdet_unit | 2000 | 0.7524 | 1.000 | 0.081 | 1.15 | 1.51 |
| diversity | 2000 | 0.7407 | 1.000 | 0.092 | 1.26 | 2.26 |

## Pre-registered predictions (`PREDICTIONS.md`)

- **P1** (≥ 4/6 cells `logdet_unit ≥ random mean − 2 pp`): **MISS** (1/6).
- **P2** (6/6 cells `logdet_unit > logdet`): **MISS** (5/6).
- **P3** (6/6 cells `logdet_unit` raw D3 < 1.2): **HIT** (6/6).

All diagnostic–accuracy relationships reported here are observational and **associated with** selection behaviour on this single frozen backbone.
