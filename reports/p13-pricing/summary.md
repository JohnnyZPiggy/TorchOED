# P13 W83 pricing example: continuous EVSI gradient vs EIG vs grid mean (§256)

- **Environment:** AMD Ryzen 7 4800H, Windows 11, Python `3.14.6`, Torch `2.15.0+cpu` (`float64`, 8 threads)
- **Command:** `.venv\Scripts\python.exe examples/p13_pricing_evsi.py`
- **Wall time:** `5.31 s` (second run reproduced `results.json` identically apart from `wall_s`)

## 1. Enumeration over 135,751 grid multisets ($k = 0$, $J = 2$)

| Policy | Design $(x_1, x_2, x_3, x_4)$ | Gross EVSI | EIG |
|---|---|---:|---:|
| Max-EVSI | `(1.0, 5.0, 5.0, 5.0)` | `1.795782236` | `2.215408399` |
| Max-EIG | `(1.0, 1.0, 5.0, 5.0)` | `1.771517803` | `2.271647391` |
| Grid mean (random) | all 135,751 multisets | `1.662228906` | — |

## 2. Experiment cost $k \sum_i x_i$ ($J = 2$)

| Cost $k$ | Max-net-EVSI design | Max net EVSI | Max-EIG design net EVSI |
|---:|---|---:|---:|
| `0.02` | `(1.0, 1.0, 1.0, 5.0)` | `1.539582271` | `1.531517803` |
| `0.05` | `(1.0, 1.0, 1.0, 5.0)` | `1.299582271` | `1.171517803` |
| `0.10` | `(1.0, 1.0, 1.0, 4.3)` | `0.910647840` | `0.571517803` |

## 3. Continuous LBFGS gradient design and $J = 3$ smoothed/MC check

| Case | Best design | Best value | Starts $\le 10^{-4}$ of best | Worst start | Diff vs grid / EIG |
|---|---|---:|---:|---:|---:|
| $J=2, k=0$ (20 seeds) | `(1.000, 5.000, 5.000, 5.000)` | `1.795782` | `16/20` | `1.771518` | `-1.45e-7` vs grid |
| $J=2, k=0.1$ (20 seeds) | `(1.000, 1.000, 1.000, 4.345)` | `0.910708` | `19/20` | `0.899582` | `+6.02e-5` vs grid |
| $J=3, k=0$ (MC $10^6$) | `(1.000, 5.000, 5.000, 5.000)` | `1.9586 ± 0.0101` | — | — | EIG: `1.9336 ± 0.0100` |

Without experiment cost ($k = 0$), the gain of EVSI over EIG is only 1.4 % (`1.7958` vs `1.7715`).
The gain grows sharply with experiment cost because EIG ignores the cost of testing high prices (`0.9106` vs `0.5715` at $k = 0.1$, a +59.3 % net advantage).
Continuous LBFGS optimization on $x = 1 + 4\,\sigma(u)$ recovers the global optimum on 16/20 starts at $k = 0$ and 19/20 at $k = 0.1$, beating the 0.1-grid optimum by `6.02e-5` at $x_4 \approx 4.345$ while occasionally stopping at local optima such as `(1, 1, 5, 5)` or `(1, 1, 1, 5)`.
Adding a third price $a = 4$ ($J = 3$) and optimizing the smoothed surrogate ($\tau = 0.02$, 20,000 common draws) yields `(1, 5, 5, 5)`, which scores `1.9586 ± 0.0101` against `1.9336 ± 0.0100` for max-EIG on $10^6$ shared plain-MC draws.
