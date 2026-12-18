# P16 W95 / RQ2: §309 Joint Bhattacharyya Bound — Falsification & C5 Pilot (#2154)

- **Host:** AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD (Windows-11-10.0.26300-SP0); Python 3.14.6 / PyTorch 2.15.0+cpu
- **Library SHA:** `05cd595bb2bbaad3d68f22992ccb437d01f57cb7`
- **Config:** `workers=8` (1 thread/worker), `D_A=400`, `MC=2000`, `D_B=200`, `step=5`, `cutoff=0.0001`
- **Wall time:** `1011.394 s` | **Summed per-seed CPU:** `7281.463 s`
- **Note:** Intervention log densities are common to all candidate graphs and omitted from `log_pred` (§309 (b)).

## Part A — Falsification (seeds 0–19, 120 evaluations)

| Case | Allocation | Mean Ĵ | Mean MC error | Min margin (SE) | 4-SE check |
|---|---|---:|---:|---:|---|
| P16-C1 | `random` | 0.8414 | 0.2535 | +33.27 | PASS |
| P16-C1 | `rate_two_stage` | 0.8312 | 0.2534 | +25.67 | PASS |
| P16-C1 | `posterior_rate_two_stage` | 0.8315 | 0.2506 | +27.19 | PASS |
| P16-C5 | `random` | 2.0484 | 0.4956 | +88.50 | PASS |
| P16-C5 | `rate_two_stage` | 2.0181 | 0.4876 | +84.80 | PASS |
| P16-C5 | `posterior_rate_two_stage` | 2.0301 | 0.4942 | +86.69 | PASS |

## Part B — Pilot Policy `joint_bc_two_stage` on P16-C5 (100 paired seeds)

| Case | Mechanism (`n`) | Policy | True-graph mass ± SE | MAP = true | z vs random | z vs obs | z vs `rate_two_stage` | Mean log BF ± SE |
|---|---|---|---:|---:|---:|---:|---:|---:|
| P16-C5 | tanh (100) | `observational` | 0.2382 ± 0.0126 | 0.28 | -1.65 | +0.00 | -0.82 | -0.62 ± 0.09 |
| P16-C5 | tanh (100) | `random` | 0.2557 ± 0.0155 | 0.31 | +0.00 | +1.65 | +0.87 | -0.61 ± 0.11 |
| P16-C5 | tanh (100) | `rate_oracle` | 0.2701 ± 0.0167 | 0.31 | +1.79 | +2.82 | +1.96 | -0.52 ± 0.10 |
| P16-C5 | tanh (100) | `rate_two_stage` | 0.2453 ± 0.0145 | 0.26 | -0.87 | +0.82 | +0.00 | -0.67 ± 0.10 |
| P16-C5 | tanh (100) | `posterior_rate_two_stage` | 0.2487 ± 0.0142 | 0.26 | -0.63 | +1.64 | +0.63 | -0.59 ± 0.09 |
| P16-C5 | tanh (100) | `joint_bc_two_stage` | 0.2471 ± 0.0142 | 0.23 | -0.75 | +0.95 | +0.30 | -0.66 ± 0.09 |

## Predictions

- **P1 (falsification, 120/120):** **HIT**
- **P2 (W26 G2, z vs `rate_two_stage` ≥ +2):** **MISS** (`z = +0.30`)
- **P3 (no loss vs `random`, z > −2):** **HIT** (`z = -0.75`)
- **P4 (Ĵ_chosen ≤ Ĵ_balanced in 100/100):** **HIT** (median relative reduction `0.0353`)
