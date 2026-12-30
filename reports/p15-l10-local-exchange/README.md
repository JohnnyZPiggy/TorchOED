# P15 / L10 — 1-Exchange Local Search on Rounded Designs vs Per-Lambda Integer Optima (#2518)

## Question & Decision
- **Decision:** **NO-GO** — on the `77` open F2/F4 instances, 1-exchange (X) shrinks median `delta_true` from `0.0213` to `0.0026` (`0.1209x <= 0.50x`, closely approaching per-lambda integer optima O at `0.0021`), **but** median certified `delta` shrinks only from `0.0753` to `0.0696` (`0.9244x > 0.75x`; even O only reaches `0.0696`).
- **A5 Decomposition Interpretation:** Using the exact decomposition `delta_true^O = delta_true^sup + (delta_true^O - delta_true^sup)` (A1, numerical/CONDITIONAL hull test with `0` INCONCLUSIVE instances at `1e-9` perturbation), across the `77` open instances: `37` have **intrinsic unsupported loss only**, `2` have **grid/tie loss only**, `3` have **both**, and `35` have **neither** (`delta_true^O <= 1e-9`). Thus the measured positive `delta_true^O` (median `0.0021`) is driven primarily by intrinsic unsupported front points (40/77 instances have `delta_true^sup > 1e-9`, median `0.0007`), with a smaller grid/tie-selection component (5/77 instances have `delta_true^O - delta_true^sup > 1e-9`, median `0.0000`). Note that better per-lambda scalarised values do not automatically guarantee better coverage; for illustration, the nondominated rational front `A = (0, 6/5)`, `B = (1/2, 121/200)`, `C = (1, 0)` has `B` optimal only on `[119/219, 121/221]` (strictly between grid weights `0.5` and `0.6`), giving `C(O) = 1/2` vs `C(S) = 0`.
- **Git SHA (`probe.py`):** `daa8201b9dd683a0c51910b3a9ac911e3af1c070`.
- **Host:** Windows-11-10.0.26300-SP0, AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD, Python 3.14.6, torch 2.15.0+cpu. Wall: `158.7383 s`, summed CPU: `1267.6719 s`.
- **Seeds:** F2 `7100..7149` (`n in {4, 6}`), F4 `7200..7249` (`n in {5, 7}`); `Lambda = linspace(0, 1, 11)`.

## R / X / O Comparison (77 Open Instances)
| Group | Open | `med delta_R` | `med delta_X` | `med delta_O` | `med dt_R` | `med dt_X` | `med dt_O` | `med dt_sup` | `med (dt_O-dt_sup)` | `med (d-dt)_R` | `med (d-dt)_X` | `med (d-dt)_O` | Mean moves | X = O all `lam` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All open** | 77 | 0.0753 | 0.0696 | 0.0696 | 0.0213 | 0.0026 | 0.0021 | 0.0007 | 0.0000 | 0.0483 | 0.0574 | 0.0594 | 4.25 | 93.5% |
| F2_n4 | 12 | 0.1298 | 0.1010 | 0.1010 | 0.0372 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0624 | 0.0997 | 0.0997 | 5.25 | 100.0% |
| F2_n6 | 23 | 0.0685 | 0.0649 | 0.0649 | 0.0230 | 0.0040 | 0.0040 | 0.0040 | 0.0000 | 0.0431 | 0.0536 | 0.0536 | 4.04 | 91.3% |
| F4_n5 | 21 | 0.0771 | 0.0768 | 0.0768 | 0.0234 | 0.0022 | 0.0022 | 0.0007 | 0.0000 | 0.0520 | 0.0670 | 0.0691 | 4.38 | 95.2% |
| F4_n7 | 21 | 0.0583 | 0.0461 | 0.0461 | 0.0166 | 0.0066 | 0.0020 | 0.0000 | 0.0000 | 0.0349 | 0.0430 | 0.0430 | 3.76 | 90.5% |

## Amendment A1–A4 Decomposition Summary (Numerical / CONDITIONAL)
| Group | Open | `intrinsic_unsupported` | `grid_tie` | `both` | `neither` | `INCONCLUSIVE` (`1e-9` hull) |
|---|---:|---:|---:|---:|---:|---:|
| **All open** | 77 | 37 | 2 | 3 | 35 | 0 |
| F2_n4 | 12 | 4 | 0 | 0 | 8 | 0 |
| F2_n6 | 23 | 13 | 0 | 2 | 8 | 0 |
| F4_n5 | 21 | 10 | 1 | 1 | 9 | 0 |
| F4_n7 | 21 | 10 | 1 | 0 | 10 | 0 |

- **A2 Ordering (`delta_true^sup <= delta_true^O + 1e-12` on all 77 instances):** PASS (`max(delta_true^sup - delta_true^O) = 0.000e+00`, tolerance `1e-12`).
- **A3 Tie handling:** Among all enumerated designs within `1e-12` of `max Phi_lambda`, ties are broken deterministically in favor of a nondominated representative (maximizing `(ell_a, ell_d)` at `lambda = 1` and `(ell_d, ell_a)` otherwise). Across all `200 * 11 = 2200` `(instance, lambda)` solves, `81` had ties and `57` dominated raw-`argmax` tie representatives were replaced by nondominated representatives.
- **A4 Hull perturbation check (`±1e-9`):** Hull classification of float64 objective values is numerical/CONDITIONAL. Testing upper-hull tolerance at `-1e-9` vs `+1e-9` yielded `0` **INCONCLUSIVE** instances out of `77`.

## Oracles
- **O1 (validity `delta^S >= delta_true^S - 1e-12` for every open instance and scheme `S in {R, X, O}`):** PASS (`min_slack = 4.504e-03`).
- **O2 (scheme R reproduces headroom probe on all 200 F2/F4 instances, same Windows-11 / Ryzen 7 4800H host):** PASS (`open_count = 77/77`, `median_delta_err = 0.000e+00`, `median_delta_true_err = 0.000e+00`).
- **O3 (`Phi_lam(O) >= Phi_lam(X) >= Phi_lam(R) - 1e-12` and `Phi_lam(O) = u_lam^int`):** PASS (`max_viol = 3.553e-15`, `u_int_err = 1.076e-15`).

## Next Question
Since 40/77 open instances exhibit intrinsic unsupported-front loss (`delta_true^sup > 1e-9`) and certified `delta` remains bounded above by the continuous-vs-integer gap (`median (delta - delta_true)_O = 0.0594`), investigate certified dichotomic search ([Math] #2525) and epsilon-constraint targets rather than weighted-sum post-rounding exchange.
