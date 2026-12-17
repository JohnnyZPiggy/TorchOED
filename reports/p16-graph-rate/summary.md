# P16-W95 §286 Rate Allocation Benchmark (#2012)

| Case | Policy | True mass ± SE | MAP=true | z vs random | z vs obs | Mean log BF |
|---|---|---:|---:|---:|---:|---:|
| P16-C1 (id, n=50) | observational | 0.4767 ± 0.0328 | 0.54 | -0.02 | 0.00 | +0.10 |
| P16-C1 (id, n=50) | random | 0.4770 ± 0.0330 | 0.55 | 0.00 | +0.02 | +0.18 |
| P16-C1 (id, n=50) | rate_oracle | 0.4864 ± 0.0334 | 0.55 | +1.06 | +0.62 | +0.23 |
| P16-C1 (id, n=50) | rate_two_stage | 0.4817 ± 0.0333 | 0.55 | +0.34 | +0.36 | +0.17 |
| P16-C2 (id, n=200) | observational | 0.4996 ± 0.0324 | 0.58 | -0.73 | 0.00 | +0.17 |
| P16-C2 (id, n=200) | random | 0.5086 ± 0.0342 | 0.55 | 0.00 | +0.73 | +0.24 |
| P16-C2 (id, n=200) | rate_oracle | 0.4970 ± 0.0333 | 0.56 | -1.28 | -0.22 | +0.15 |
| P16-C2 (id, n=200) | rate_two_stage | 0.4956 ± 0.0333 | 0.58 | -1.06 | -0.42 | +0.12 |
| P16-C3 (id, n=100) | observational | 0.4773 ± 0.0323 | 0.56 | -0.69 | 0.00 | +0.14 |
| P16-C3 (id, n=100) | random | 0.4867 ± 0.0332 | 0.55 | 0.00 | +0.69 | +0.19 |
| P16-C3 (id, n=100) | rate_oracle | 0.5057 ± 0.0343 | 0.57 | +1.70 | +1.91 | +0.29 |
| P16-C3 (id, n=100) | rate_two_stage | 0.5080 ± 0.0340 | 0.61 | +1.25 | +2.76 | +0.26 |
| P16-C5 (tanh, n=100) | observational | 0.2382 ± 0.0126 | 0.28 | -1.65 | 0.00 | -0.62 |
| P16-C5 (tanh, n=100) | random | 0.2557 ± 0.0155 | 0.31 | 0.00 | +1.65 | -0.61 |
| P16-C5 (tanh, n=100) | rate_oracle | 0.2701 ± 0.0167 | 0.31 | +1.79 | +2.82 | -0.52 |
| P16-C5 (tanh, n=100) | rate_two_stage | 0.2453 ± 0.0145 | 0.26 | -0.87 | +0.82 | -0.67 |

Across 100 paired seeds (0–99, `max_iter=200`, 1 412.8 s on 1 thread), `rate_two_stage` beats `observational` by ≥ 2 SE only on P16-C3 (z = +2.76) and does not beat `random` by ≥ 2 SE on any case (losing to `random` on P16-C2 at z = -1.06 and P16-C5 at z = -0.87, and essentially tying on P16-C1 at z = +0.34).
The gap from `rate_two_stage` to `rate_oracle` is small on the linear cases (-0.0047 on C1, -0.0014 on C2, +0.0023 on C3) where `rate_oracle` itself never beats `random` by 2 SE.
On nonlinear tanh P16-C5, `rate_oracle` beats `observational` (z = +2.82) and leads `random` (z = +1.79), whereas `rate_two_stage` drops 0.0248 behind `rate_oracle` and falls below `random` (2/100 oracle and 4/100 two-stage seeds fell back to balanced).
Strict supergraph alternatives are not targeted by the rate design (dropped for `rate_oracle`: C1 `[5, 7]`, C2 `[2, 6]`, C3 `[4]`, C5 `[6, 7]`), and alternatives with uniform-ξ rate < 0.005 nats/unit are not targeted either.
