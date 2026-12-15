# P13 Decision-Focused OED Example (§254, §261)

Command: `.venv\Scripts\python.exe examples/p13_decision_focused.py` (wall time 11.08 s, down from 14.17 s and 152.12 s; robust brackets use `robust_evsi(..., tol=1e-4, max_iter=2000)`)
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

Note: TV uses the interior-point LP solver with best-bracket tracking (#1891, #1935) and KL uses the interior-point dual search (#1910). Every new TV bracket contains the previous optimum and 26/30 lie inside the previous bracket to 1e-6 (the other 4 had width 0.000000 before and now have matching upper bounds with width 5e-6 to 1.9e-5); all 30 TV rows reach `tol` in at most 25 iterations (max width 0.000019, down from 2 033 iterations on the two former problem rows), and all 30 KL rows reach `tol` in at most 26 iterations (max width 0.000122).

| Case | Experiment | Ambiguity | Nominal Gross EVSI | Robust Bracket [lower, upper] | Width | Iterations |
|---|---|---|---:|---:|---:|---:|
| P13-C1 | d0 (r=0), rep=1 | TV eps=0.05 | 4.233474 | [5.465260, 5.465260] | 0.000000 | 9 |
| P13-C1 | d0 (r=0), rep=2 | TV eps=0.05 | 4.233474 | [5.465260, 5.465260] | 0.000000 | 9 |
| P13-C1 | d1 (r=2), rep=1 | TV eps=0.05 | 1.944840 | [3.054703, 3.054704] | 0.000000 | 16 |
| P13-C1 | d1 (r=2), rep=2 | TV eps=0.05 | 2.650095 | [3.817962, 3.817968] | 0.000006 | 21 |
| P13-C1 | d2 (r=5), rep=1 | TV eps=0.05 | 0.935109 | [1.671674, 1.671674] | 0.000000 | 15 |
| P13-C1 | d2 (r=5), rep=2 | TV eps=0.05 | 1.548915 | [2.478164, 2.478168] | 0.000004 | 21 |
| P13-C1 | d0 (r=0), rep=1 | TV eps=0.1 | 4.233474 | [6.665260, 6.665260] | 0.000000 | 9 |
| P13-C1 | d0 (r=0), rep=2 | TV eps=0.1 | 4.233474 | [6.665260, 6.665260] | 0.000000 | 9 |
| P13-C1 | d1 (r=2), rep=1 | TV eps=0.1 | 1.944840 | [4.148026, 4.148026] | 0.000000 | 16 |
| P13-C1 | d1 (r=2), rep=2 | TV eps=0.1 | 2.650095 | [4.971197, 4.971202] | 0.000006 | 19 |
| P13-C1 | d2 (r=5), rep=1 | TV eps=0.1 | 0.935109 | [2.510920, 2.510920] | 0.000000 | 14 |
| P13-C1 | d2 (r=5), rep=2 | TV eps=0.1 | 1.548915 | [3.470188, 3.470193] | 0.000005 | 20 |
| P13-C1 | d0 (r=0), rep=1 | KL rho=0.02 | 4.233474 | [4.894120, 4.894125] | 0.000005 | 0 |
| P13-C1 | d0 (r=0), rep=2 | KL rho=0.02 | 4.233474 | [4.894120, 4.894125] | 0.000005 | 0 |
| P13-C1 | d1 (r=2), rep=1 | KL rho=0.02 | 1.944840 | [2.494901, 2.494962] | 0.000061 | 24 |
| P13-C1 | d1 (r=2), rep=2 | KL rho=0.02 | 2.650095 | [3.248912, 3.248974] | 0.000062 | 26 |
| P13-C1 | d2 (r=5), rep=1 | KL rho=0.02 | 0.935109 | [1.224194, 1.224212] | 0.000018 | 20 |
| P13-C1 | d2 (r=5), rep=2 | KL rho=0.02 | 1.548915 | [1.971701, 1.971729] | 0.000028 | 23 |
| P13-C1 | d0 (r=0), rep=1 | KL rho=0.05 | 4.233474 | [5.288033, 5.288037] | 0.000005 | 0 |
| P13-C1 | d0 (r=0), rep=2 | KL rho=0.05 | 4.233474 | [5.288033, 5.288037] | 0.000005 | 0 |
| P13-C1 | d1 (r=2), rep=1 | KL rho=0.05 | 1.944840 | [2.827320, 2.827388] | 0.000068 | 23 |
| P13-C1 | d1 (r=2), rep=2 | KL rho=0.05 | 2.650095 | [3.612904, 3.612970] | 0.000066 | 26 |
| P13-C1 | d2 (r=5), rep=1 | KL rho=0.05 | 0.935109 | [1.422762, 1.422780] | 0.000018 | 20 |
| P13-C1 | d2 (r=5), rep=2 | KL rho=0.05 | 1.548915 | [2.245173, 2.245213] | 0.000039 | 23 |
| P13-C2 | d0 (p=3), rep=1 | TV eps=0.05 | 0.199983 | [0.187823, 0.187823] | 0.000000 | 13 |
| P13-C2 | d0 (p=3), rep=2 | TV eps=0.05 | 0.200000 | [0.187838, 0.187838] | 0.000000 | 17 |
| P13-C2 | d1 (p=6), rep=1 | TV eps=0.05 | 0.899939 | [0.879673, 0.879673] | 0.000000 | 13 |
| P13-C2 | d1 (p=6), rep=2 | TV eps=0.05 | 0.900000 | [0.879730, 0.879730] | 0.000000 | 25 |
| P13-C2 | d2 (both), rep=1 | TV eps=0.05 | 1.099925 | [1.079659, 1.079659] | 0.000001 | 16 |
| P13-C2 | d2 (both), rep=2 | TV eps=0.05 | 1.100000 | [1.079711, 1.079730] | 0.000019 | 18 |
| P13-C2 | d0 (p=3), rep=1 | TV eps=0.1 | 0.199983 | [0.159447, 0.159447] | 0.000000 | 13 |
| P13-C2 | d0 (p=3), rep=2 | TV eps=0.1 | 0.200000 | [0.159459, 0.159459] | 0.000000 | 17 |
| P13-C2 | d1 (p=6), rep=1 | TV eps=0.1 | 0.899939 | [0.869888, 0.869888] | 0.000000 | 13 |
| P13-C2 | d1 (p=6), rep=2 | TV eps=0.1 | 0.900000 | [0.869932, 0.869932] | 0.000000 | 17 |
| P13-C2 | d2 (both), rep=1 | TV eps=0.1 | 1.099925 | [1.057368, 1.057368] | 0.000000 | 17 |
| P13-C2 | d2 (both), rep=2 | TV eps=0.1 | 1.100000 | [1.057425, 1.057432] | 0.000008 | 19 |
| P13-C2 | d0 (p=3), rep=1 | KL rho=0.02 | 0.199983 | [0.161469, 0.161551] | 0.000082 | 13 |
| P13-C2 | d0 (p=3), rep=2 | KL rho=0.02 | 0.200000 | [0.161483, 0.161564] | 0.000082 | 13 |
| P13-C2 | d1 (p=6), rep=1 | KL rho=0.02 | 0.899939 | [0.900852, 0.900949] | 0.000097 | 12 |
| P13-C2 | d1 (p=6), rep=2 | KL rho=0.02 | 0.900000 | [0.900908, 0.901005] | 0.000097 | 12 |
| P13-C2 | d2 (both), rep=1 | KL rho=0.02 | 1.099925 | [1.086104, 1.086219] | 0.000115 | 13 |
| P13-C2 | d2 (both), rep=2 | KL rho=0.02 | 1.100000 | [1.086173, 1.086288] | 0.000115 | 13 |
| P13-C2 | d0 (p=3), rep=1 | KL rho=0.05 | 0.199983 | [0.134284, 0.134364] | 0.000080 | 12 |
| P13-C2 | d0 (p=3), rep=2 | KL rho=0.05 | 0.200000 | [0.134295, 0.134375] | 0.000080 | 12 |
| P13-C2 | d1 (p=6), rep=1 | KL rho=0.05 | 0.899939 | [0.897532, 0.897631] | 0.000099 | 13 |
| P13-C2 | d1 (p=6), rep=2 | KL rho=0.05 | 0.900000 | [0.897583, 0.897681] | 0.000098 | 13 |
| P13-C2 | d2 (both), rep=1 | KL rho=0.05 | 1.099925 | [1.069167, 1.069289] | 0.000122 | 14 |
| P13-C2 | d2 (both), rep=2 | KL rho=0.05 | 1.100000 | [1.069232, 1.069354] | 0.000122 | 14 |
| P13-C3 | d0, rep=1 | TV eps=0.05 | 0.031040 | [0.056588, 0.056588] | 0.000000 | 9 |
| P13-C3 | d1, rep=1 | TV eps=0.05 | 0.023609 | [0.106001, 0.106001] | 0.000000 | 8 |
| P13-C3 | d2, rep=1 | TV eps=0.05 | 0.072966 | [0.145707, 0.145707] | 0.000000 | 8 |
| P13-C3 | d0, rep=1 | TV eps=0.1 | 0.031040 | [0.082164, 0.082164] | 0.000000 | 9 |
| P13-C3 | d1, rep=1 | TV eps=0.1 | 0.023609 | [0.188687, 0.188687] | 0.000000 | 9 |
| P13-C3 | d2, rep=1 | TV eps=0.1 | 0.072966 | [0.218447, 0.218447] | 0.000000 | 8 |
| P13-C3 | d0, rep=1 | KL rho=0.02 | 0.031040 | [0.059843, 0.059843] | 0.000000 | 0 |
| P13-C3 | d1, rep=1 | KL rho=0.02 | 0.023609 | [0.117224, 0.117224] | 0.000000 | 0 |
| P13-C3 | d2, rep=1 | KL rho=0.02 | 0.072966 | [0.154987, 0.154987] | 0.000000 | 0 |
| P13-C3 | d0, rep=1 | KL rho=0.05 | 0.031040 | [0.078842, 0.078842] | 0.000000 | 0 |
| P13-C3 | d1, rep=1 | KL rho=0.05 | 0.023609 | [0.179742, 0.179742] | 0.000000 | 0 |
| P13-C3 | d2, rep=1 | KL rho=0.05 | 0.072966 | [0.209288, 0.209288] | 0.000000 | 0 |

- **P13-C1:** Robust gross EVSI ranking **matches** nominal across all four ambiguity sets (`d0 (r=0), rep=1/2` tied > `d1 (r=2), rep=2` > `d1 (r=2), rep=1` > `d2 (r=5), rep=2` > `d2 (r=5), rep=1`, all non-tied brackets disjoint). After subtracting cost, the best experiment **does not change**: `d0 (r=0), rep=1` remains strictly best in all four ambiguity sets.
- **P13-C2:** Robust gross EVSI ranking **matches** nominal (`d2 > d1 > d0`): under TV (`eps=0.05, 0.1`), all six designs are strictly separated (`d2 rep=2 > d2 rep=1 > d1 rep=2 > d1 rep=1 > d0 rep=2 > d0 rep=1`); under KL (`rho=0.02, 0.05`), `d2 > d1 > d0` are strictly separated while each `rep=2` vs `rep=1` pair overlaps within bracket width. After subtracting cost, the best experiment **does not change**: `d1 (p=6), rep=1` remains strictly best in all four ambiguity sets.
- **P13-C3:** Robust gross EVSI ranking **differs** from nominal (`d2 > d0 > d1`) in all four ambiguity sets, strictly separating as `d2, rep=1 > d1, rep=1 > d0, rep=1`. After subtracting cost, the best experiment remains `d0, rep=1` under TV `eps=0.05` (`0.006588` vs `0.006001` for `d1`, disjoint), and **changes** to `d1, rep=1` under TV `eps=0.1` (`0.088687` vs `0.032164`), KL `rho=0.02` (`0.017224` vs `0.009843`), and KL `rho=0.05` (`0.079742` vs `0.028842`).
