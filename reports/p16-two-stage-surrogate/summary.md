# P16 W95 / S RQ2: Posterior-Prior Bhattacharyya Surrogate vs §286 Rate Two-Stage (#2076)

| Case | Policy | True mass ± SE | MAP=true | z vs rnd | z vs obs | z vs rate2 | Mean log BF |
|---|---|---:|---:|---:|---:|---:|---:|
| P16-C1 (n=50) | observational | 0.4767 ± 0.0328 | 0.54 | -0.02 | 0.00 | -0.36 | +0.10 |
| P16-C1 (n=50) | random | 0.4770 ± 0.0330 | 0.55 | 0.00 | +0.02 | -0.34 | +0.18 |
| P16-C1 (n=50) | rate_oracle | 0.4864 ± 0.0334 | 0.55 | +1.06 | +0.62 | +0.33 | +0.23 |
| P16-C1 (n=50) | rate_two_stage | 0.4817 ± 0.0333 | 0.55 | +0.34 | +0.36 | 0.00 | +0.17 |
| P16-C1 (n=50) | **surrogate_two_stage** | **0.5032 ± 0.0341** | **0.55** | **+2.19** | +1.97 | **+2.04** | **+0.33** |
| P16-C1 (n=50) | surrogate_oracle | 0.4723 ± 0.0326 | 0.55 | -0.30 | -0.42 | -0.59 | +0.11 |
| P16-C2 (n=200) | observational | 0.4996 ± 0.0324 | 0.58 | -0.73 | 0.00 | +0.42 | +0.17 |
| P16-C2 (n=200) | random | 0.5086 ± 0.0342 | 0.55 | 0.00 | +0.73 | +1.06 | +0.24 |
| P16-C2 (n=200) | rate_oracle | 0.4970 ± 0.0333 | 0.56 | -1.28 | -0.22 | +0.12 | +0.15 |
| P16-C2 (n=200) | rate_two_stage | 0.4956 ± 0.0333 | 0.58 | -1.06 | -0.42 | 0.00 | +0.12 |
| P16-C2 (n=200) | **surrogate_two_stage** | **0.5209 ± 0.0346** | **0.60** | +0.97 | **+2.23** | **+3.13** | **+0.29** |
| P16-C2 (n=200) | surrogate_oracle | 0.5034 ± 0.0326 | 0.59 | -0.44 | +0.59 | +0.75 | +0.17 |
| P16-C3 (n=100) | observational | 0.4773 ± 0.0323 | 0.56 | -0.69 | 0.00 | -2.76 | +0.14 |
| P16-C3 (n=100) | random | 0.4867 ± 0.0332 | 0.55 | 0.00 | +0.69 | -1.25 | +0.19 |
| P16-C3 (n=100) | rate_oracle | 0.5057 ± 0.0343 | 0.57 | +1.70 | +1.91 | -0.14 | +0.29 |
| P16-C3 (n=100) | rate_two_stage | 0.5080 ± 0.0340 | 0.61 | +1.25 | +2.76 | 0.00 | +0.26 |
| P16-C3 (n=100) | **surrogate_two_stage** | **0.5211 ± 0.0344** | **0.60** | +1.85 | **+2.67** | +0.72 | **+0.34** |
| P16-C3 (n=100) | surrogate_oracle | 0.5055 ± 0.0352 | 0.55 | +0.94 | +1.49 | -0.13 | +0.26 |

Across 100 paired seeds (0–99, library SHA `7658704cc8857fc8f2962f7210c721dd87bd351e`, 1 254.3 s on 1 CPU thread), all four #2070 baselines reproduce their published table to 4 decimals. On P16-C1, `surrogate_two_stage` beats `random` (z = +2.19) and `rate_two_stage` (z = +2.04) by ≥ 2 SE and narrowly misses 2 SE vs `observational` (z = +1.97); on P16-C2 it beats `observational` (z = +2.23) and `rate_two_stage` (z = +3.13) by ≥ 2 SE but does not beat `random` by 2 SE (z = +0.97); on P16-C3 it beats `observational` by ≥ 2 SE (z = +2.67) and leads `random` (z = +1.85) and `rate_two_stage` (z = +0.72) below 2 SE, with no losses to any baseline on any case.
`surrogate_two_stage` outperforms `surrogate_oracle` on all three cases (+0.0309 on C1, +0.0175 on C2, +0.0156 on C3) because conditioning stage 2 on the stage-1 posterior concentrates budget on the active posterior competitors rather than all 8 uniform-prior graphs. The §296 a-posteriori `ratio_certificate` medians are modest (0.2076 on C1, min 0.0148; 0.2601 on C2, min 0.0035; 0.2392 on C3, min 0.0137), while mean worst-case `guarantee` values are small under strongly skewed stage-1 posteriors (0.0104, 0.0039, 0.0125).
