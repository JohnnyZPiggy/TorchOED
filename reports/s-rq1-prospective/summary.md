# Phase S RQ1 — Prospective Pre-Registered Test on DBpedia-14 (#2258)

Library `6ea628c01910`; AMD Ryzen 7 4800H with Radeon Graphics (4 threads), Python 3.14.6, torch 2.15.0+cpu, transformers 5.27.1, datasets 5.2.0; wall 48.4 s / CPU 147.6 s (feature extraction wall 966.4 s, CPU not recorded in initial cache); `..\.sae-p14-w87\venv\Scripts\python.exe benchmarks/p14/rq1_prospective.py`.
Model `HuggingFaceTB/SmolLM2-135M@93efa2f097d5`; DBpedia-14 `fancyzhx/dbpedia_14@9abd46cf7fc8` (card license `cc-by-sa-3.0`, 14 topic classes, pool 15 000 / val 1 000 / test 4 500; split seed 1487; index hashes `5fab0161` / `9fe7726e` / `8af87a4e`). Selected `alpha = 0.1` (top edge of pre-registered grid).

| Dataset | k | Selector | Held-out acc | D1 coverage | D2 TV | D3 norm ratio | D4 lev ratio |
|---|---:|---|---:|---:|---:|---:|---:|
| DBpedia-14 | 500 | random (5 seeds) | 0.7125 ± 0.0035 | 1.000 | 0.068 | 1.00 | 1.00 |
| DBpedia-14 | 500 | logdet | 0.6624 | 1.000 | 0.098 | 1.26 | 1.72 |
| DBpedia-14 | 500 | diversity | 0.6147 | 1.000 | 0.143 | 1.44 | 3.20 |
| DBpedia-14 | 2000 | random (5 seeds) | 0.7702 ± 0.0013 | 1.000 | 0.032 | 1.00 | 1.00 |
| DBpedia-14 | 2000 | logdet | 0.7362 | 1.000 | 0.070 | 1.21 | 1.59 |
| DBpedia-14 | 2000 | diversity | 0.7407 | 1.000 | 0.092 | 1.26 | 2.26 |

## Pre-registered predictions (`PREDICTIONS.md`)

- **P1:** **HIT** (`logdet` < `random` mean at k=500: True, k=2000: True).
- **P2:** **HIT** (`D4 >= 1.5` and `D3 >= 1.2` for `logdet` at k=500: True, k=2000: True).
- **P3 (warning rule):** **4/4** hits.
  - `logdet_k500`: warn=True, acc-rand=-5.01 pp (drop>2pp=True) → **HIT**
  - `diversity_k500`: warn=True, acc-rand=-9.79 pp (drop>2pp=True) → **HIT**
  - `logdet_k2000`: warn=True, acc-rand=-3.40 pp (drop>2pp=True) → **HIT**
  - `diversity_k2000`: warn=True, acc-rand=-2.95 pp (drop>2pp=True) → **HIT**

All diagnostic–accuracy relationships reported here are observational and **associated with** selection behaviour on this single frozen backbone and dataset.
