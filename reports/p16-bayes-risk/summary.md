# P16 W95 Bayes-Risk Allocation Benchmark (P16-C1..C3, 200 seeds, #1962)

Environment: AMD Ryzen 7 4800H (`AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`), Python `3.14.6`, PyTorch `2.15.0+cpu`, 1 thread, float64, seeds `0..199` (common random numbers across policies per seed; separate generator for `random` allocation draws), `tau = 1.0`, `kappa = 1.0`, wall time `37.53 s`. Command: `.venv\Scripts\python.exe reports/p16-bayes-risk/run.py`.

| Case | Policy | Counts `[obs, do(0..q-1)]` | Mean SE ± SE | Mean PostVar | Cal z | vs random z | vs effect z | Bayes risk (20k) ± SE |
|---|---|---|---:|---:|---:|---:|---:|---:|
| P16-C1 | `bayes_risk` | `[20,0,0,0,0,30]` | 0.01651 ± 0.00296 | 0.01530 | +0.48 | -0.44 | +1.18 | 0.01779 ± 0.00015 |
| P16-C1 | `effect` | `[17,0,0,0,17,16]` | 0.01262 ± 0.00189 | 0.01468 | -1.22 | -1.77 | 0.00 | 0.01780 ± 0.00015 |
| P16-C1 | `random` | per-seed (bal `[0,10,10,10,10,10]`) | 0.01815 ± 0.00296 | 0.02380 | -1.91 | 0.00 | +1.77 | 0.02635 ± 0.00022 |
| P16-C1 | `observational` | `[50,0,0,0,0,0]` | 0.01286 ± 0.00216 | 0.01520 | -1.16 | -1.72 | +0.09 | 0.01779 ± 0.00015 |
| P16-C2 | `bayes_risk` | `[200,0,0,0,0,0]` | 0.02753 ± 0.00560 | 0.02228 | +1.09 | +0.34 | identical allocation | 0.02336 ± 0.00024 |
| P16-C2 | `effect` | `[200,0,0,0,0,0]` | 0.02753 ± 0.00560 | 0.02228 | +1.09 | +0.34 | 0.00 | 0.02336 ± 0.00024 |
| P16-C2 | `random` | per-seed (bal `[0,40,40,40,40,40]`) | 0.02548 ± 0.00305 | 0.03326 | -2.21 | 0.00 | -0.34 | 0.03462 ± 0.00034 |
| P16-C2 | `observational` | `[200,0,0,0,0,0]` | 0.02753 ± 0.00560 | 0.02228 | +1.09 | +0.34 | identical allocation | 0.02336 ± 0.00024 |
| P16-C3 | `bayes_risk` | `[0,0,0,0,0,0,0,100,0]` | 0.01997 ± 0.00385 | 0.01892 | +0.35 | -0.75 | identical allocation | 0.01708 ± 0.00015 |
| P16-C3 | `effect` | `[0,0,0,0,0,0,0,100,0]` | 0.01997 ± 0.00385 | 0.01892 | +0.35 | -0.75 | 0.00 | 0.01708 ± 0.00015 |
| P16-C3 | `random` | per-seed (bal `[0,13,13,13,13,12,12,12,12]`) | 0.02412 ± 0.00588 | 0.02682 | -0.55 | 0.00 | +0.75 | 0.02539 ± 0.00022 |
| P16-C3 | `observational` | `[100,0,0,0,0,0,0,0,0]` | 0.02646 ± 0.00520 | 0.02527 | +0.30 | +0.39 | +4.79 | 0.02275 ± 0.00020 |

## Findings

In 200 paired prior-draw replicates using common random numbers (negative paired z means lower squared error), `bayes_risk` does not beat `random` by 2 SE on any case (`z = -0.44` on P16-C1, `+0.34` on P16-C2, `-0.75` on P16-C3) at n = 200 replicates despite lower 20 000-draw Bayes risk on all three cases. Compared to `effect`, `bayes_risk` produces the identical allocation on P16-C2 (`[200,0,0,0,0,0]`) and P16-C3 (`[0,0,0,0,0,0,0,100,0]`) with identical per-seed errors (`paired z = 0`), and shows a non-significant loss on P16-C1 (`0.01651` vs `0.01262`, `z = +1.18`) while matching `effect` to four decimals in 20 000-draw Bayes risk (`0.01779` vs `0.01780`). On P16-C3, both `bayes_risk` and `effect` strongly beat `observational` under common random numbers (`observational` vs `effect`: `z = +4.79`, SE `0.02646` vs `0.01997`). Posterior uncertainty is calibrated across all cases (`|calibration z| <= 1.22` for all fixed policies; `-2.21` for `random` on P16-C2). Per §280 (b), `R(n)` is neither submodular nor supermodular, so the greedy `bayes_risk_allocation` output carries no optimality certificate.
