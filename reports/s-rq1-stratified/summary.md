# Phase S RQ1 — Class-Quota Logdet vs Stratified Random (#2027)

Frozen SmolLM2-135M SVD-64 features (protocol v2, `alpha = 1e-4`, seeds 0–4, `relax_iter = 200`, wall `234.5 s` on AMD Ryzen 7 4800H, library SHA `3a4d1a2c`, `random` reference from #2024 `4c9fb316`).

| Dataset | k | Selector | Test acc | D1 cov | D2 TV | z vs ref |
|---|---|---|---|---|---|---|
| BANKING77 | 500 | `random` (#2024) | 0.4998 ± 0.0053 | 0.995 | 0.149 | — |
| BANKING77 | 500 | `strat_random` | 0.5287 ± 0.0066 | 1.000 | 0.018 | — |
| BANKING77 | 500 | `logdet_cover` | 0.1640 | 1.000 | 0.320 | −63.58 (vs `random`) |
| BANKING77 | 500 | `logdet_prop` | 0.2425 | 1.000 | 0.018 | −43.46 (vs `strat_random`) |
| BANKING77 | 2000 | `random` (#2024) | 0.7242 ± 0.0031 | 1.000 | 0.064 | — |
| BANKING77 | 2000 | `strat_random` | 0.7245 ± 0.0036 | 1.000 | 0.005 | — |
| BANKING77 | 2000 | `logdet_cover` | 0.5247 | 1.000 | 0.210 | −64.85 (vs `random`) |
| BANKING77 | 2000 | `logdet_prop` | 0.5656 | 1.000 | 0.005 | −44.44 (vs `strat_random`) |
| CLINC150 | 500 | `random` (#2024) | 0.4762 ± 0.0056 | 0.961 | 0.224 | — |
| CLINC150 | 500 | `strat_random` | 0.5364 ± 0.0045 | 1.000 | 0.067 | — |
| CLINC150 | 500 | `logdet_cover` | 0.3624 | 1.000 | 0.281 | −20.35 (vs `random`) |
| CLINC150 | 500 | `logdet_prop` | 0.3833 | 1.000 | 0.067 | −33.72 (vs `strat_random`) |
| CLINC150 | 2000 | `random` (#2024) | 0.7302 ± 0.0025 | 1.000 | 0.103 | — |
| CLINC150 | 2000 | `strat_random` | 0.7407 ± 0.0023 | 1.000 | 0.017 | — |
| CLINC150 | 2000 | `logdet_cover` | 0.5727 | 1.000 | 0.241 | −62.91 (vs `random`) |
| CLINC150 | 2000 | `logdet_prop` | 0.6253 | 1.000 | 0.017 | −49.95 (vs `strat_random`) |

**Pre-registered predictions:** **P1 2/2 HIT** (BANKING77 k=2000 HIT, CLINC150 k=2000 HIT), **P2 0/4 MISS** (all 4 cells MISS), **P3 0/4 MISS** (all 4 cells MISS).
P1 holds: enforcing full class coverage alone leaves `logdet_cover` far below `random` at `k = 2000` (z = −64.85, −62.91).
P2 fails: matching the exact class counts removes D2 label shift but `logdet_prop` still trails `strat_random` by 11.5–28.6 pp (z = −33.72 to −49.95) across all four cells.
P3 fails: within-class logdet selection underperforms within-class uniform sampling on every cell.
