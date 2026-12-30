# P15 / L10 — 1-Exchange Local Search on Rounded Designs vs Per-Lambda Integer Optima (#2518)

## Question & Decision
- **Decision:** **NO-GO** — on the `77` open F2/F4 instances, 1-exchange (X) shrinks median `delta_true` from `0.0213` to `0.0026` (`0.1209x <= 0.50x`, nearly reaching per-lambda integer optima O at `0.0022`), **but** median certified `delta` shrinks only from `0.0753` to `0.0696` (`0.9244x > 0.75x`; even O only reaches `0.0696`). Because `median delta_true^O = 0.0022 > 0` (and the full supported subset still has `median delta_true^sup = 0.0007 > 0`), the residual coverage gap is partly due to unsupported front points that no weighted-sum scalarisation reaches.
- **Git SHA (`probe.py`):** `9425417096b1a6312714a4828f4ed76b6bd75026`.
- **Host:** Windows-11-10.0.26300-SP0, AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD, Python 3.14.6, torch 2.15.0+cpu. Wall: `155.4152 s`, summed CPU: `1241.0781 s`.
- **Seeds:** F2 `7100..7149` (`n in {4, 6}`), F4 `7200..7249` (`n in {5, 7}`); `Lambda = linspace(0, 1, 11)`.

## R / X / O Comparison (77 Open Instances)
| Group | Open | `med delta_R` | `med delta_X` | `med delta_O` | `med dt_R` | `med dt_X` | `med dt_O` | `med dt_sup` | `med (d-dt)_R` | `med (d-dt)_X` | `med (d-dt)_O` | Mean moves | X = O all `lam` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All open** | 77 | 0.0753 | 0.0696 | 0.0696 | 0.0213 | 0.0026 | 0.0022 | 0.0007 | 0.0483 | 0.0574 | 0.0594 | 4.25 | 93.5% |
| F2_n4 | 12 | 0.1298 | 0.1010 | 0.1010 | 0.0372 | 0.0000 | 0.0000 | 0.0000 | 0.0624 | 0.0997 | 0.0997 | 5.25 | 100.0% |
| F2_n6 | 23 | 0.0685 | 0.0649 | 0.0649 | 0.0230 | 0.0040 | 0.0040 | 0.0040 | 0.0431 | 0.0536 | 0.0536 | 4.04 | 91.3% |
| F4_n5 | 21 | 0.0771 | 0.0768 | 0.0768 | 0.0234 | 0.0022 | 0.0022 | 0.0007 | 0.0520 | 0.0670 | 0.0691 | 4.38 | 95.2% |
| F4_n7 | 21 | 0.0583 | 0.0461 | 0.0461 | 0.0166 | 0.0066 | 0.0066 | 0.0000 | 0.0349 | 0.0430 | 0.0430 | 3.76 | 90.5% |

## Oracles
- **O1 (validity `delta^S >= delta_true^S - 1e-12` for every open instance and scheme `S in {R, X, O}`):** PASS (`min_slack = 4.504e-03`).
- **O2 (scheme R reproduces headroom probe on all 200 F2/F4 instances, same Windows-11 / Ryzen 7 4800H host):** PASS (`open_count = 77/77`, `median_delta_err = 0.000e+00`, `median_delta_true_err = 0.000e+00`).
- **O3 (`Phi_lam(O) >= Phi_lam(X) >= Phi_lam(R) - 1e-12` and `Phi_lam(O) = u_lam^int`):** PASS (`max_viol = 3.553e-15`, `u_int_err = 0.000e+00`).

## Next Question
Since `median delta_true^O > 0` (`0.0022`) and `median delta_true^sup > 0` (`0.0007`), investigate epsilon-constraint (rather than weighted-sum) rounding targets and their §271 bound.
