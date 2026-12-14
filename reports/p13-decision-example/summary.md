# P13 Decision-Focused OED Example (§254)

Command: `.venv\Scripts\python.exe examples/p13_decision_focused.py`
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
