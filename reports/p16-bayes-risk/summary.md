# P16 W95 Bayes-Risk Allocation Benchmark (P16-C1..C3, 200 seeds, #1962)

Environment: AMD Ryzen 7 4800H (`AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`), Python `3.14.6`, PyTorch `2.15.0+cpu`, 1 thread, float64, seeds `0..199`, `tau = 1.0`, `kappa = 1.0`, wall time `37.29 s`. Command: `.venv\Scripts\python.exe reports/p16-bayes-risk/run.py`.

| Case | Policy | Counts `[obs, do(0..q-1)]` | Mean SE ± SE | Mean PostVar | Cal z | vs random z | vs effect z | Bayes risk (20k) ± SE |
|---|---|---|---:|---:|---:|---:|---:|---:|
| P16-C1 | `bayes_risk` | `[20,0,0,0,0,30]` | 0.01387 ± 0.00221 | 0.01516 | -0.64 | -1.92 | +0.40 | 0.01779 ± 0.00015 |
| P16-C1 | `effect` | `[17,0,0,0,17,16]` | 0.01272 ± 0.00206 | 0.01453 | -0.95 | -2.00 | 0.00 | 0.01780 ± 0.00015 |
| P16-C1 | `random` | per-seed (bal `[0,10,10,10,10,10]`) | 0.02293 ± 0.00495 | 0.02158 | +0.37 | 0.00 | +2.00 | 0.02635 ± 0.00022 |
| P16-C1 | `observational` | `[50,0,0,0,0,0]` | 0.01480 ± 0.00261 | 0.01459 | +0.10 | -2.11 | +0.70 | 0.01779 ± 0.00015 |
| P16-C2 | `bayes_risk` | `[200,0,0,0,0,0]` | 0.02337 ± 0.00477 | 0.02224 | +0.30 | -0.88 | +0.09 | 0.02336 ± 0.00024 |
| P16-C2 | `effect` | `[200,0,0,0,0,0]` | 0.02291 ± 0.00335 | 0.02189 | +0.35 | -1.00 | 0.00 | 0.02336 ± 0.00024 |
| P16-C2 | `random` | per-seed (bal `[0,40,40,40,40,40]`) | 0.02839 ± 0.00480 | 0.03168 | -0.76 | 0.00 | +1.00 | 0.03462 ± 0.00034 |
| P16-C2 | `observational` | `[200,0,0,0,0,0]` | 0.02073 ± 0.00278 | 0.02183 | -0.47 | -1.49 | -0.60 | 0.02336 ± 0.00024 |
| P16-C3 | `bayes_risk` | `[0,0,0,0,0,0,0,100,0]` | 0.01532 ± 0.00234 | 0.01898 | -1.71 | -2.70 | -0.75 | 0.01708 ± 0.00015 |
| P16-C3 | `effect` | `[0,0,0,0,0,0,0,100,0]` | 0.01763 ± 0.00255 | 0.01818 | -0.22 | -1.58 | 0.00 | 0.01708 ± 0.00015 |
| P16-C3 | `random` | per-seed (bal `[0,13,13,13,13,12,12,12,12]`) | 0.02415 ± 0.00353 | 0.02757 | -1.22 | 0.00 | +1.58 | 0.02539 ± 0.00022 |
| P16-C3 | `observational` | `[100,0,0,0,0,0,0,0,0]` | 0.02373 ± 0.00475 | 0.02468 | -0.21 | -0.08 | +1.23 | 0.02275 ± 0.00020 |

## Findings

In 200 paired prior-draw replicates (negative paired z means lower squared error), `bayes_risk` beats `random` by at least 2 SE only on P16-C3 (`z = -2.70`), falls just short on P16-C1 (`z = -1.92`), and does not reach 2 SE on P16-C2 (`z = -0.88`). `bayes_risk` does not beat `effect` by 2 SE on any case (`z = +0.40` on P16-C1, `+0.09` on P16-C2, `-0.75` on P16-C3), with a slight non-significant loss to `effect` on P16-C1 (`0.01387` vs `0.01272`) and identical allocations to `effect` on P16-C2 (`[200,0,0,0,0,0]`) and P16-C3 (`[0,0,0,0,0,0,0,100,0]`). Under the 20 000-draw `effect_bayes_risk` objective, `bayes_risk` and `effect` are statistically indistinguishable on all three cases and both substantially lower Bayes risk than `random` (and than `observational` on P16-C3, while `observational` ties them on P16-C1 and P16-C2). Posterior uncertainty is calibrated across all 12 case-policy pairs, with `|calibration z| <= 1.71` for `E[SE - Var] = 0`. Per §280 (b), `R(n)` is neither submodular nor supermodular, so the greedy `bayes_risk_allocation` output carries no optimality certificate.
