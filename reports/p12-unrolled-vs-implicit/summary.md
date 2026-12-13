# P12 unrolled versus implicit differentiation

AMD Ryzen 7 4800H with Radeon Graphics          (8 physical cores, 16 logical CPUs), Windows-11-10.0.26300-SP0, Python 3.14.6, Torch 2.15.0+cpu. Main SHA `9a33efff05b6518919bef05f3baad8152969ffbf`.

From the source checkout with TorchOED importable, run `python reports/p12-unrolled-vs-implicit/run.py --wall-limit 1274` to regenerate the raw observations.

All solves used seeded, float64 CPU inputs and Torch's thread count equal to the number of physical cores. The reference is a central difference at 1e-6 using fresh approximate designs. Times are medians of three forward/backward calls after one warm-up. Peak memory is the isolated worker's process peak working set or RSS, including Torch and the Python interpreter. Forward estimates above 8 GB skip allocation. The reference and method subprocess budgets are recorded when reached.

Gradcheck: PASS. Final controller wall time 550.41 s. The first bounded run took 495.45 s and exposed a 135 s subprocess cap on the largest implicit row. The final run used a 540 s cap for that row within the remaining total budget.

| m | p | Method | State | Reference gradient | Gradient | Relative error | Forward s | Backward s | Peak MiB | Certificate / evidence |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 50 | 3 | implicit | PASS | 2.12539 | 2.12539 | 2.02134e-08 | 0.0331057 | 0.0008287 | 212.879 | certified=true |
| 50 | 3 | 100 | PASS | 2.12539 | 2.12504 | 0.000165567 | 0.0253391 | 0.0381266 | 213.055 | 0.999988 |
| 50 | 3 | 1000 | PASS | 2.12539 | 2.12539 | 2.02143e-08 | 0.202227 | 0.34294 | 234.609 | 1 |
| 50 | 3 | 10000 | PASS | 2.12539 | 2.12539 | 2.02143e-08 | 2.63644 | 3.96582 | 437.465 | 1 |
| 1000 | 5 | implicit | PASS | -0.353261 | -0.35326 | 7.88149e-07 | 0.194068 | 0.0015886 | 213.105 | certified=true |
| 1000 | 5 | 100 | PASS | -0.353261 | 0.663004 | 2.87681 | 0.0402653 | 0.0584713 | 223.094 | 0.998253 |
| 1000 | 5 | 1000 | PASS | -0.353261 | 0.193903 | 1.54889 | 0.439663 | 0.65001 | 326.703 | 0.999991 |
| 1000 | 5 | 10000 | PASS | -0.353261 | -0.352805 | 0.00128901 | 4.42663 | 7.50163 | 1356.91 | 1 |
| 10000 | 10 | implicit | PASS | -0.949104 | -0.949105 | 2.19728e-08 | 6.00459 | 0.0023757 | 223.328 | certified=true |
| 10000 | 10 | 100 | PASS | -0.949104 | -0.994989 | 0.048345 | 0.193543 | 0.36179 | 411.176 | 0.991961 |
| 10000 | 10 | 1000 | PASS | -0.949104 | -0.956445 | 0.00773393 | 1.95504 | 4.3128 | 2133.5 | 0.999879 |
| 10000 | 10 | 10000 | SKIPPED | -0.949104 | — | — | — | — | — | estimated 27.2 GB |
| 100000 | 10 | implicit | PASS | -1.46963 | -1.46963 | 4.97594e-08 | 37.4706 | 0.0340366 | 281.465 | certified=true |
| 100000 | 10 | 100 | PASS | -1.46963 | -0.727121 | 0.505237 | 2.30623 | 4.6689 | 1974.05 | 0.994003 |
| 100000 | 10 | 1000 | SKIPPED | -1.46963 | — | — | — | — | — | estimated 27.2 GB |
| 100000 | 10 | 10000 | SKIPPED | -1.46963 | — | — | — | — | — | estimated 272 GB |

Relative gradient error ranged from 2.02e-08 to 7.88e-07 for measured implicit rows and 2.02e-08 to 2.88 for measured unrolled rows.
Median forward time ranged from 0.0331 to 37.5 s for measured implicit rows and 0.0253 to 4.43 s for measured unrolled rows.
Peak working set ranged from 213 to 281 MiB for measured implicit rows and 213 to 2.13e+03 MiB for measured unrolled rows.
