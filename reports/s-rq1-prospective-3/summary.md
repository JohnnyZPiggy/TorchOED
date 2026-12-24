# Phase S RQ1 — Third Prospective Pre-Registered Test on LexGLUE LEDGAR (#2284)

Library `234f4b79705a`; AMD Ryzen 7 4800H with Radeon Graphics (4 threads), Python 3.14.6, torch 2.15.0+cpu, transformers 5.27.1, datasets 5.2.0; eval wall 129.8 s / CPU 475.4 s (feature extraction wall 1117.2 s / CPU 4400.5 s); `..\.sae-p14-w87\venv\Scripts\python.exe benchmarks/p14/rq1_prospective_3.py`.
Model `HuggingFaceTB/SmolLM2-135M@93efa2f097d5`; LEDGAR `coastalcph/lex_glue@c23fdff1a6bf` (config `ledgar`, card license `cc-by-4.0`, 100 classes, pool 15 000 / val 1 000 / test 4 500; split seed 1487; index hashes `12bf185f` / `af867936` / `13bd0c31`). Selected `alpha = 0.01`.

| Dataset | k | Selector | Held-out acc | D1 coverage | D2 TV | D3 norm ratio | D4 lev ratio |
|---|---:|---|---:|---:|---:|---:|---:|
| LEDGAR | 500 | random (5 seeds) | 0.3089 ± 0.0059 | 0.916 | 0.163 | 1.00 | 0.99 |
| LEDGAR | 500 | logdet | 0.2096 | 0.910 | 0.236 | 1.45 | 2.43 |
| LEDGAR | 500 | diversity | 0.1993 | 0.910 | 0.244 | 1.54 | 3.49 |
| LEDGAR | 2000 | random (5 seeds) | 0.4416 ± 0.0019 | 0.992 | 0.072 | 1.00 | 0.99 |
| LEDGAR | 2000 | logdet | 0.3593 | 0.990 | 0.155 | 1.32 | 1.95 |
| LEDGAR | 2000 | diversity | 0.3667 | 1.000 | 0.145 | 1.24 | 2.06 |

## Pre-registered predictions (`PREDICTIONS.md`)

- **P1:** **HIT** (`logdet` < `random` mean at k=500: True, k=2000: True).
- **P2:** **HIT** (`D4 >= 1.5` and `D3 >= 1.2` for `logdet` at k=500: True, k=2000: True).
- **P3 (warning rule):** **4/4** hits.
  - `logdet_k500`: warn=True, acc-rand=-9.94 pp (drop>2pp=True) → **HIT**
  - `diversity_k500`: warn=True, acc-rand=-10.96 pp (drop>2pp=True) → **HIT**
  - `logdet_k2000`: warn=True, acc-rand=-8.22 pp (drop>2pp=True) → **HIT**
  - `diversity_k2000`: warn=True, acc-rand=-7.49 pp (drop>2pp=True) → **HIT**

All diagnostic–accuracy relationships reported here are observational and **associated with** selection behaviour on this single frozen backbone and dataset.
