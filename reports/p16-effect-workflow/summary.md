# P16 Exit: End-to-End Causal Effect Intervention Selection (#1937)

## Identifiability Conditions
- Known directed acyclic graph (DAG) with known topological order and independent Gaussian node errors with known noise standard deviations `sigma`.
- Randomized single-node interventions (`do(X_j ~ N(0, 1))`, `s = 1`) and observational units (`empty` target), with prior `w ~ N(0, I)` (`tau = 1`) on every edge.
- Units targeting node `j` are excluded from node `j`'s conjugate posterior; `effect_posterior` (§272 (d)) is exact under this model (float64, not outward-rounded).

Command: `python examples/p16_effect_workflow.py --full` (1000 replicates, 1 CPU thread, wall time 293.81 s, AMD Ryzen 7 4800H, Python 3.14.6, PyTorch 2.15.0+cpu).

## P16-C1 (q = 5, n = 30, 3 stages)
| Policy | MSE | Mean Var | Cov (1.96 sd) | Var - Uniform | z |
|---|---:|---:|---:|---:|---:|
| uniform | 0.045439 | 0.042615 | 0.937 | +0.000000 +- 0.000000 | +0.85 |
| observational | 0.025516 | 0.028551 | 0.960 | -0.014064 +- 0.000800 | -1.91 |
| adaptive | 0.034271 | 0.032371 | 0.940 | -0.010243 +- 0.000655 | +0.63 |
| oracle | 0.033045 | 0.032202 | 0.943 | -0.010412 +- 0.000662 | +0.36 |

## P16-C2 (q = 5, n = 30, 3 stages)
| Policy | MSE | Mean Var | Cov (1.96 sd) | Var - Uniform | z |
|---|---:|---:|---:|---:|---:|
| uniform | 0.205790 | 0.205329 | 0.957 | +0.000000 +- 0.000000 | +0.03 |
| observational | 0.157352 | 0.154598 | 0.941 | -0.050731 +- 0.003747 | +0.19 |
| adaptive | 0.161730 | 0.164746 | 0.951 | -0.040584 +- 0.003102 | -0.33 |
| oracle | 0.170390 | 0.165782 | 0.949 | -0.039548 +- 0.002926 | +0.45 |

## P16-C3 (q = 8, n = 48, 3 stages)
| Policy | MSE | Mean Var | Cov (1.96 sd) | Var - Uniform | z |
|---|---:|---:|---:|---:|---:|
| uniform | 0.061607 | 0.053917 | 0.938 | +0.000000 +- 0.000000 | +2.05 |
| observational | 0.049199 | 0.047588 | 0.956 | -0.006330 +- 0.000881 | +0.40 |
| adaptive | 0.034691 | 0.040120 | 0.956 | -0.013797 +- 0.000855 | -2.18 |
| oracle | 0.034691 | 0.040120 | 0.956 | -0.013797 +- 0.000855 | -2.18 |

## Findings
- Posterior calibration holds across all 12 case-policy pairs (`|z| <= 2.18`), consistent with `E[SE - variance] = 0` under adaptive selection.
- Normal-approximation `mean +- 1.96 sd` intervals achieve empirical coverage between 0.937 and 0.960 across all cases and policies.
- `adaptive` reduces mean posterior variance relative to `uniform` on every case: `-0.010243 +- 0.000655` (C1), `-0.040584 +- 0.003102` (C2), and `-0.013797 +- 0.000855` (C3).
- `adaptive` closely matches the `oracle` reference on C1 and C2 and coincides with `oracle` on C3; on P16-C1, `adaptive` and `oracle` can differ across hosts within ~1 SE because of near-tie integer rounding.
- `observational` outperforms `adaptive` on P16-C1 and P16-C2 (where stage 1's uniform interventions discard observations on downstream nodes), whereas `adaptive` beats `observational` on P16-C3 (`0.040120` vs `0.047588` mean variance; `0.034691` vs `0.049199` MSE).
