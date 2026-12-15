# P13 Decision-Focused OED Example (§254, §261)

Command: `.venv\Scripts\python.exe examples/p13_decision_focused.py` (wall time 152.12 s; robust brackets use `robust_evsi(..., tol=1e-4, max_iter=2000)`)
Environment: AMD Ryzen 7 4800H (8 threads / 16 logical CPUs), Windows-11-10.0.26300-SP0, Python 3.14.6, PyTorch 2.15.0+cpu; `benchmarks/p13/cases.py --check` passed (3 frozen cases).

## P13-C1 — Newsvendor with clipped additive demand observations
| Experiment | Cost | EIG (nats) | Gross EVSI | Net EVSI | Regret |
|---|---:|---:|---:|---:|---:|
| d0 (r=0), rep=1 | 2.00 | 2.202226 | 4.233474 | 2.233474 | 0.000000 |
| d0 (r=0), rep=2 | 4.00 | 2.202226 | 4.233474 | 0.233474 | 0.000000 |
| d1 (r=2), rep=1 | 0.80 | 0.766816 | 1.944840 | 1.144840 | 2.288635 |
| d1 (r=2), rep=2 | 1.60 | 1.153544 | 2.650095 | 1.050095 | 1.583380 |
| d2 (r=5), rep=1 | 0.20 | 0.349516 | 0.935109 | 0.735109 | 3.298365 |
| d2 (r=5), rep=2 | 0.40 | 0.613553 | 1.548915 | 1.148915 | 2.684559 |

| Rule | Choice | Cost | Realized Net EVSI | Gap to Best |
|---|---|---:|---:|---:|
| Random (uniform) | uniform over 6 | — | 1.090984 | 1.142490 |
| Max EIG | d0 (r=0), rep=1 | 2.00 | 2.233474 | 0.000000 |
| Max Net EVSI | d0 (r=0), rep=1 | 2.00 | 2.233474 | 0.000000 |

P13-C1: max-EIG and max-net-EVSI choose the same experiment (`d0 (r=0), rep=1`), with a net-EVSI difference of `0.000000`.

## P13-C2 — Pricing with independent buyer-count experiments
| Experiment | Cost | EIG (nats) | Gross EVSI | Net EVSI | Regret |
|---|---:|---:|---:|---:|---:|
| d0 (p=3), rep=1 | 0.50 | 0.500355 | 0.199983 | -0.300017 | 2.300017 |
| d0 (p=3), rep=2 | 1.00 | 0.500402 | 0.200000 | -0.800000 | 2.300000 |
| d1 (p=6), rep=1 | 0.50 | 0.693085 | 0.899939 | 0.399939 | 1.600061 |
| d1 (p=6), rep=2 | 1.00 | 0.693147 | 0.900000 | -0.100000 | 1.600000 |
| d2 (both), rep=1 | 1.00 | 1.029575 | 1.099925 | 0.099925 | 1.400075 |
| d2 (both), rep=2 | 2.00 | 1.029653 | 1.100000 | -0.900000 | 1.400000 |

| Rule | Choice | Cost | Realized Net EVSI | Gap to Best |
|---|---|---:|---:|---:|
| Random (uniform) | uniform over 6 | — | -0.266692 | 0.666631 |
| Max EIG | d2 (both), rep=2 | 2.00 | -0.900000 | 1.299939 |
| Max Net EVSI | d1 (p=6), rep=1 | 0.50 | 0.399939 | 0.000000 |

P13-C2: max-EIG (`d2 (both), rep=2`) and max-net-EVSI (`d1 (p=6), rep=1`) choose different experiments; max-net-EVSI improves net EVSI by `1.299939`.

## P13-C3 — Seeded resource allocation with three experiments
| Experiment | Cost | EIG (nats) | Gross EVSI | Net EVSI | Regret |
|---|---:|---:|---:|---:|---:|
| d0, rep=1 | 0.05 | 0.309395 | 0.031040 | -0.018960 | 0.101276 |
| d1, rep=1 | 0.10 | 0.427447 | 0.023609 | -0.076391 | 0.108707 |
| d2, rep=1 | 0.20 | 0.323152 | 0.072966 | -0.127034 | 0.059350 |

| Rule | Choice | Cost | Realized Net EVSI | Gap to Best |
|---|---|---:|---:|---:|
| Random (uniform) | uniform over 3 | — | -0.074128 | 0.055168 |
| Max EIG | d1, rep=1 | 0.10 | -0.076391 | 0.057431 |
| Max Net EVSI | d0, rep=1 | 0.05 | -0.018960 | 0.000000 |

P13-C3: max-EIG (`d1, rep=1`) and max-net-EVSI (`d0, rep=1`) choose different experiments; max-net-EVSI improves net EVSI by `0.057431`.

## Robust Gross EVSI Brackets (§261)

Note: brackets did not reach `tol` (all rows at `max_iter = 2000`); they are valid but loose bounds, and negative lower ends (`P13-C1`) reflect looseness, since robust gross EVSI ≥ 0.

| Case | Experiment | Ambiguity | Nominal Gross EVSI | Robust Bracket [lower, upper] | Width | Iterations |
|---|---|---|---:|---:|---:|---:|
| P13-C1 | d0 (r=0), rep=1 | TV eps=0.05 | 4.233474 | [-0.859136, 5.722523] | 6.581659 | 2000 |
| P13-C1 | d0 (r=0), rep=2 | TV eps=0.05 | 4.233474 | [-0.859136, 5.722523] | 6.581659 | 2000 |
| P13-C1 | d1 (r=2), rep=1 | TV eps=0.05 | 1.944840 | [-2.324719, 3.456916] | 5.781635 | 2000 |
| P13-C1 | d1 (r=2), rep=2 | TV eps=0.05 | 2.650095 | [-8.210397, 4.200031] | 12.410428 | 2000 |
| P13-C1 | d2 (r=5), rep=1 | TV eps=0.05 | 0.935109 | [-3.944334, 1.979018] | 5.923351 | 2000 |
| P13-C1 | d2 (r=5), rep=2 | TV eps=0.05 | 1.548915 | [-9.619156, 2.978591] | 12.597748 | 2000 |
| P13-C1 | d0 (r=0), rep=1 | TV eps=0.1 | 4.233474 | [-0.296251, 6.923012] | 7.219264 | 2000 |
| P13-C1 | d0 (r=0), rep=2 | TV eps=0.1 | 4.233474 | [-0.296251, 6.923012] | 7.219264 | 2000 |
| P13-C1 | d1 (r=2), rep=1 | TV eps=0.1 | 1.944840 | [-1.677295, 4.747265] | 6.424561 | 2000 |
| P13-C1 | d1 (r=2), rep=2 | TV eps=0.1 | 2.650095 | [-7.476604, 5.384870] | 12.861473 | 2000 |
| P13-C1 | d2 (r=5), rep=1 | TV eps=0.1 | 0.935109 | [-3.173909, 2.894730] | 6.068639 | 2000 |
| P13-C1 | d2 (r=5), rep=2 | TV eps=0.1 | 1.548915 | [-8.870437, 4.224715] | 13.095151 | 2000 |
| P13-C1 | d0 (r=0), rep=1 | KL rho=0.02 | 4.233474 | [-0.975107, 5.164709] | 6.139816 | 2000 |
| P13-C1 | d0 (r=0), rep=2 | KL rho=0.02 | 4.233474 | [-0.975107, 5.164709] | 6.139816 | 2000 |
| P13-C1 | d1 (r=2), rep=1 | KL rho=0.02 | 1.944840 | [-2.447727, 2.773996] | 5.221723 | 2000 |
| P13-C1 | d1 (r=2), rep=2 | KL rho=0.02 | 2.650095 | [-8.425263, 3.544601] | 11.969864 | 2000 |
| P13-C1 | d2 (r=5), rep=1 | KL rho=0.02 | 0.935109 | [-4.194025, 1.512405] | 5.706430 | 2000 |
| P13-C1 | d2 (r=5), rep=2 | KL rho=0.02 | 1.548915 | [-9.898372, 2.400175] | 12.298547 | 2000 |
| P13-C1 | d0 (r=0), rep=1 | KL rho=0.05 | 4.233474 | [-0.876499, 5.558243] | 6.434742 | 2000 |
| P13-C1 | d0 (r=0), rep=2 | KL rho=0.05 | 4.233474 | [-0.876499, 5.558243] | 6.434742 | 2000 |
| P13-C1 | d1 (r=2), rep=1 | KL rho=0.05 | 1.944840 | [-2.270102, 3.109771] | 5.379873 | 2000 |
| P13-C1 | d1 (r=2), rep=2 | KL rho=0.05 | 2.650095 | [-8.262582, 3.920413] | 12.182994 | 2000 |
| P13-C1 | d2 (r=5), rep=1 | KL rho=0.05 | 0.935109 | [-3.943611, 1.705132] | 5.648743 | 2000 |
| P13-C1 | d2 (r=5), rep=2 | KL rho=0.05 | 1.548915 | [-9.738910, 2.744399] | 12.483309 | 2000 |
| P13-C2 | d0 (p=3), rep=1 | TV eps=0.05 | 0.199983 | [-0.078271, 0.244886] | 0.323157 | 2000 |
| P13-C2 | d0 (p=3), rep=2 | TV eps=0.05 | 0.200000 | [-0.252351, 0.244903] | 0.497254 | 2000 |
| P13-C2 | d1 (p=6), rep=1 | TV eps=0.05 | 0.899939 | [0.572739, 0.944841] | 0.372102 | 2000 |
| P13-C2 | d1 (p=6), rep=2 | TV eps=0.05 | 0.900000 | [0.188429, 0.944903] | 0.756474 | 2000 |
| P13-C2 | d2 (both), rep=1 | TV eps=0.05 | 1.099925 | [0.193712, 1.144828] | 0.951116 | 2000 |
| P13-C2 | d2 (both), rep=2 | TV eps=0.05 | 1.100000 | [-0.490837, 1.144903] | 1.635740 | 2000 |
| P13-C2 | d0 (p=3), rep=1 | TV eps=0.1 | 0.199983 | [-0.093834, 0.251050] | 0.344885 | 2000 |
| P13-C2 | d0 (p=3), rep=2 | TV eps=0.1 | 0.200000 | [-0.265748, 0.251068] | 0.516816 | 2000 |
| P13-C2 | d1 (p=6), rep=1 | TV eps=0.1 | 0.899939 | [0.585283, 0.951006] | 0.365722 | 2000 |
| P13-C2 | d1 (p=6), rep=2 | TV eps=0.1 | 0.900000 | [0.208408, 0.951068] | 0.742660 | 2000 |
| P13-C2 | d2 (both), rep=1 | TV eps=0.1 | 1.099925 | [0.209120, 1.150992] | 0.941872 | 2000 |
| P13-C2 | d2 (both), rep=2 | TV eps=0.1 | 1.100000 | [-0.484478, 1.151068] | 1.635546 | 2000 |
| P13-C2 | d0 (p=3), rep=1 | KL rho=0.02 | 0.199983 | [-0.033574, 0.199509] | 0.233083 | 2000 |
| P13-C2 | d0 (p=3), rep=2 | KL rho=0.02 | 0.200000 | [-0.168224, 0.221280] | 0.389505 | 2000 |
| P13-C2 | d1 (p=6), rep=1 | KL rho=0.02 | 0.899939 | [0.636113, 0.961149] | 0.325036 | 2000 |
| P13-C2 | d1 (p=6), rep=2 | KL rho=0.02 | 0.900000 | [0.277433, 1.007566] | 0.730132 | 2000 |
| P13-C2 | d2 (both), rep=1 | KL rho=0.02 | 1.099925 | [0.284244, 1.171276] | 0.887032 | 2000 |
| P13-C2 | d2 (both), rep=2 | KL rho=0.02 | 1.100000 | [-0.417337, 1.199723] | 1.617060 | 2000 |
| P13-C2 | d0 (p=3), rep=1 | KL rho=0.05 | 0.199983 | [-0.026479, 0.180009] | 0.206488 | 2000 |
| P13-C2 | d0 (p=3), rep=2 | KL rho=0.05 | 0.200000 | [-0.139471, 0.206440] | 0.345912 | 2000 |
| P13-C2 | d1 (p=6), rep=1 | KL rho=0.05 | 0.899939 | [0.666077, 0.967007] | 0.300930 | 2000 |
| P13-C2 | d1 (p=6), rep=2 | KL rho=0.05 | 0.900000 | [0.326280, 1.034558] | 0.708278 | 2000 |
| P13-C2 | d2 (both), rep=1 | KL rho=0.05 | 1.099925 | [0.331162, 1.177608] | 0.846446 | 2000 |
| P13-C2 | d2 (both), rep=2 | KL rho=0.05 | 1.100000 | [-0.376096, 1.224395] | 1.600491 | 2000 |
| P13-C3 | d0, rep=1 | TV eps=0.05 | 0.031040 | [0.008749, 0.057047] | 0.048298 | 2000 |
| P13-C3 | d1, rep=1 | TV eps=0.05 | 0.023609 | [0.051181, 0.109609] | 0.058429 | 2000 |
| P13-C3 | d2, rep=1 | TV eps=0.05 | 0.072966 | [0.104674, 0.146093] | 0.041419 | 2000 |
| P13-C3 | d0, rep=1 | TV eps=0.1 | 0.031040 | [0.043991, 0.084532] | 0.040541 | 2000 |
| P13-C3 | d1, rep=1 | TV eps=0.1 | 0.023609 | [0.141948, 0.194298] | 0.052351 | 2000 |
| P13-C3 | d2, rep=1 | TV eps=0.1 | 0.072966 | [0.176372, 0.220334] | 0.043962 | 2000 |
| P13-C3 | d0, rep=1 | KL rho=0.02 | 0.031040 | [0.013772, 0.060746] | 0.046974 | 2000 |
| P13-C3 | d1, rep=1 | KL rho=0.02 | 0.023609 | [0.061337, 0.121151] | 0.059814 | 2000 |
| P13-C3 | d2, rep=1 | KL rho=0.02 | 0.072966 | [0.114239, 0.156087] | 0.041848 | 2000 |
| P13-C3 | d0, rep=1 | KL rho=0.05 | 0.031040 | [0.042751, 0.082717] | 0.039966 | 2000 |
| P13-C3 | d1, rep=1 | KL rho=0.05 | 0.023609 | [0.126295, 0.185523] | 0.059228 | 2000 |
| P13-C3 | d2, rep=1 | KL rho=0.05 | 0.072966 | [0.167984, 0.212516] | 0.044532 | 2000 |

- **P13-C1:** Robust ranking vs nominal gross EVSI is **not separated** (all six designs' brackets overlap across all four ambiguity sets at `max_iter=2000`).
- **P13-C2:** Robust ranking of the top designs vs nominal gross EVSI is **not separated** (`d1 (p=6), rep=1` separates above `d0 (p=3), rep=1/2` in all four ambiguity sets, matching nominal order, while `d1` and `d2` brackets overlap).
- **P13-C3:** Robust ranking **differs** from nominal gross EVSI (`d0 > d1`) on `d1, rep=1` vs `d0, rep=1` under TV `eps=0.1` (`[0.141948, 0.194298]` vs `[0.043991, 0.084532]`), KL `rho=0.02` (`[0.061337, 0.121151]` vs `[0.013772, 0.060746]`), and KL `rho=0.05` (`[0.126295, 0.185523]` vs `[0.042751, 0.082717]`), where `d1` strictly separates above `d0`; `d2, rep=1` vs `d1, rep=1` is not separated.
