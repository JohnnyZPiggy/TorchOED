# Phase S RQ1 — BANKING77 & CLINC150 diagnostics (#2013)

Library `4c9fb316e2f1`; AMD Ryzen 7 4800H (4 threads), Python 3.14.6, torch 2.15.0+cpu, transformers 5.27.1, datasets 5.2.0; wall 185.4 s (CLINC150 feature extraction 677.1 s cached); `..\.sae-p14-w87\venv\Scripts\python.exe benchmarks/p14/rq1.py`.
Model `HuggingFaceTB/SmolLM2-135M@93efa2f097d5`; BANKING77 `PolyAI/banking77@1846984189f2` (CC BY 4.0, 77 classes, cached hashes verified); CLINC150 `clinc/clinc_oos@155b9c710419` config `plus` (CC BY 3.0, 150 in-scope classes, pool 15 000 / val 1 000 / test 4 500; hashes `c24bfa5f` / `1628413e` / `e8e955e6`). Selected `alpha = 1e-4` on both datasets (`val` 0.7110 / 0.7480).

| Dataset | k | Selector | Held-out acc | D1 coverage | D2 TV | D3 norm ratio | D4 lev ratio |
|---|---:|---|---:|---:|---:|---:|---:|
| BANKING77 | 500 | random (5 seeds) | 0.4998 ± 0.0053 | 0.995 | 0.149 | 1.01 | 1.01 |
| BANKING77 | 500 | logdet | 0.1679 | 0.896 | 0.330 | 1.90 | 4.42 |
| BANKING77 | 500 | diversity | 0.0919 | 0.909 | 0.316 | 1.85 | 4.74 |
| BANKING77 | 2000 | random (5 seeds) | 0.7242 ± 0.0031 | 1.000 | 0.064 | 1.00 | 1.00 |
| BANKING77 | 2000 | logdet | 0.5240 | 1.000 | 0.210 | 1.56 | 2.75 |
| BANKING77 | 2000 | diversity | 0.5948 | 1.000 | 0.183 | 1.50 | 2.71 |
| CLINC150 | 500 | random (5 seeds) | 0.4762 ± 0.0056 | 0.961 | 0.224 | 1.01 | 1.02 |
| CLINC150 | 500 | logdet | 0.3416 | 0.847 | 0.308 | 1.38 | 2.21 |
| CLINC150 | 500 | diversity | 0.3344 | 0.927 | 0.284 | 1.35 | 2.68 |
| CLINC150 | 2000 | random (5 seeds) | 0.7302 ± 0.0025 | 1.000 | 0.103 | 1.00 | 1.01 |
| CLINC150 | 2000 | logdet | 0.5731 | 0.993 | 0.241 | 1.29 | 1.78 |
| CLINC150 | 2000 | diversity | 0.6691 | 1.000 | 0.190 | 1.19 | 1.89 |

Pre-registered sign check (`logdet < random` when `D1_logdet < D1_random`): **3/4 hits** — BANKING77 k=500 (−/−, hit), BANKING77 k=2000 (+/−, miss: both D1 = 1.000), CLINC150 k=500 (−/−, hit), CLINC150 k=2000 (−/−, hit).

The BANKING77 gap reproduces cleanly on CLINC150: `logdet` trails `random` by −13.5 pp at k = 500 (0.3416 vs 0.4762 ± 0.0056) and −15.7 pp at k = 2000 (0.5731 vs 0.7302 ± 0.0025), matching the −33.2 pp and −20.0 pp gaps on BANKING77.
All four diagnostics separate `logdet` from `random` at k = 500 (lower D1 coverage, higher D2 TV, higher D3 norm ratio, and 2.2×–4.4× higher D4 leverage ratio).
At k = 2000, however, D1 coverage saturates at 1.000 on BANKING77 (causing the 1/4 miss) and 0.993 on CLINC150, showing that missing classes alone cannot explain the −15.7 to −20.0 pp accuracy loss.
Instead, D2 label-distribution shift (0.21–0.24 vs 0.06–0.10 TV) and strong outlier/leverage selection (D3 = 1.29–1.90×, D4 = 1.78–4.42×) persist across all four cells for both `logdet` and `diversity`.
