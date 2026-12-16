# P16 W95 Certified Optimality Gap Report (P16-C1..C3, §282, #1990)

Environment: AMD Ryzen 7 4800H (`AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`), Python `3.14.6`, PyTorch `2.15.0+cpu`, 1 thread, library SHA `f7479883e550a4c80923b763fa08c6d35c4a155e`, `tau = kappa = 1.0`, `100 000` draws (seed `282`), wall time `98.59 s`. Command: `.venv\Scripts\python.exe reports/p16-risk-gap/run.py`.

| Case | Policy | Counts `[obs, do(0..q-1)]` | `L*` (§282) | `B(n)` | `R̂ ± SE` (100k) | Gap `R̂ - L*` | Rel gap | 95% upper gap |
|---|---|---|---:|---:|---:|---:|---:|---:|
| P16-C1 | `bayes_risk` | `[20,0,0,0,0,30]` | 0.013786 | 0.013786 | 0.017655 ± 0.000066 | 0.003870 | 21.92% | 0.003979 |
| P16-C1 | `effect` | `[17,0,0,0,17,16]` | 0.013786 | 0.013786 | 0.017653 ± 0.000066 | 0.003867 | 21.91% | 0.003976 |
| P16-C1 | `observational` | `[50,0,0,0,0,0]` | 0.013786 | 0.013786 | 0.017655 ± 0.000066 | 0.003869 | 21.92% | 0.003978 |
| P16-C1 | `random` | `[0,10,10,10,10,10]` | 0.013786 | 0.019816 | 0.026233 ± 0.000099 | 0.012448 | 47.45% | 0.012610 |
| P16-C2 | `bayes_risk` | `[200,0,0,0,0,0]` | 0.016656 | 0.016656 | 0.023017 ± 0.000104 | 0.006361 | 27.64% | 0.006532 |
| P16-C2 | `effect` | `[200,0,0,0,0,0]` | 0.016656 | 0.016656 | 0.023017 ± 0.000104 | 0.006361 | 27.64% | 0.006532 |
| P16-C2 | `observational` | `[200,0,0,0,0,0]` | 0.016656 | 0.016656 | 0.023017 ± 0.000104 | 0.006361 | 27.64% | 0.006532 |
| P16-C2 | `random` | `[0,40,40,40,40,40]` | 0.016656 | 0.023749 | 0.034153 ± 0.000151 | 0.017497 | 51.23% | 0.017745 |
| P16-C3 | `bayes_risk` | `[0,0,0,0,0,0,0,100,0]` | 0.013956 | 0.013956 | 0.016841 ± 0.000065 | 0.002885 | 17.13% | 0.002993 |
| P16-C3 | `effect` | `[0,0,0,0,0,0,0,100,0]` | 0.013956 | 0.013956 | 0.016841 ± 0.000065 | 0.002885 | 17.13% | 0.002993 |
| P16-C3 | `observational` | `[100,0,0,0,0,0,0,0,0]` | 0.013956 | 0.019046 | 0.022423 ± 0.000089 | 0.008467 | 37.76% | 0.008613 |
| P16-C3 | `random` | `[0,13,13,13,13,12,12,12,12]` | 0.013956 | 0.020787 | 0.024911 ± 0.000097 | 0.010955 | 43.98% | 0.011115 |

The best certified relative optimality gaps are `21.91%` on P16-C1 (`effect`), `27.64%` on P16-C2 (`bayes_risk`/`effect`/`observational`), and `17.13%` on P16-C3 (`bayes_risk`/`effect`). `bayes_risk` ties for the smallest gap on P16-C2 and P16-C3 (identical allocations to `effect`) and is statistically tied with `effect` and `observational` on P16-C1 (`21.92%` vs `21.91%`, difference `< 0.05 SE`). Because `L*` is a deterministic lower bound on `min R(n)` while `R̂` is a 100 000-draw Monte Carlo estimate, the reported gap `R̂ - L*` is a statistical optimality gap carrying only the Monte Carlo error of `R̂` (quantified by the one-sided 95% upper end `R̂ + 1.645 SE - L*`). These 17–28% gaps are loose mainly because the §282 genie/Jensen bound itself has `B(n)/R(n) ≈ 0.72–0.83` here (comparable to `0.60–0.69` on the §282 (d) chain) even where `B(n) = L*`, rather than proving that `bayes_risk` or `effect` is 17–28% suboptimal.
