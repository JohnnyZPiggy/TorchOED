# Phase S S1 / RQ3: Same-Host CPU Baseline on Frozen S1 Cases (Issue #2086)

- **CPU:** x86_64 (16 logical cores; 1 thread per row)
- **Python / PyTorch:** 3.13.16 / 2.15.0+cpu
- **Library SHA:** `04fe94cf7da31ba4dc45ac49e0c390ad9e4a7783`
- **Total wall time:** 1667.06 s

| Case | Criterion | Method | Wall (s) | Iters | Certificate | Reason | Status | Peak RSS (MiB) |
|---|---|---|---:|---:|---:|---|---|---:|
| S1-A1 | D | pairwise | 0.897 | 1155 | 0.99999919 |  | PASS | 273.2 |
| S1-A1 | D | away | 1.140 | 2283 | 0.99999905 |  | PASS | 268.6 |
| S1-A1 | D | multiplicative | 3.893 | 4517 | 0.99999900 |  | PASS | 263.5 |
| S1-A1 | A | pairwise | 5.354 | 2781 | 0.99999902 |  | PASS | 268.7 |
| S1-A1 | A | away | 5.701 | 4209 | 0.99999905 |  | PASS | 272.9 |
| S1-A1 | A | multiplicative | 7.790 | 4000 | 0.99999900 |  | PASS | 265.4 |
| S1-A2 | D | pairwise | 5.937 | 1613 | 0.99999901 |  | PASS | 298.3 |
| S1-A2 | D | away | 8.836 | 3098 | 0.99999907 |  | PASS | 306.3 |
| S1-A2 | D | multiplicative | 179.777 | 7212 | 0.99999900 |  | PASS | 298.4 |
| S1-A2 | A | pairwise | 54.491 | 2305 | 0.99999908 |  | PASS | 310.5 |
| S1-A2 | A | away | 51.037 | 3722 | 0.99999905 |  | PASS | 342.8 |
| S1-A2 | A | multiplicative | 300.274 | - | - | timeout | CAP | - |
| S1-A3 | D | pairwise | 54.331 | 1128 | 0.99999909 |  | PASS | 602.2 |
| S1-A3 | D | away | 91.337 | 2377 | 0.99999902 |  | PASS | 594.5 |
| S1-A3 | D | multiplicative | 0.000 | - | - | dropped (30-min budget) | DROPPED | - |
| S1-A3 | A | pairwise | 300.319 | - | - | timeout | CAP | - |
| S1-A3 | A | away | 300.240 | - | - | timeout | CAP | - |
| S1-A3 | A | multiplicative | 0.000 | - | - | dropped (30-min budget) | DROPPED | - |
| S1-M1 | D | interior | 4.674 | 67 | 0.99999973 | certified | PASS | 625.8 |
| S1-M1 | A | interior | 11.871 | 43 | 0.99999989 | certified | PASS | 678.6 |
| S1-M2 | D | interior | 70.203 | 130 | 0.99999974 | certified | PASS | 3794.1 |
| S1-M2 | A | interior | 144.278 | 127 | 0.99999939 | certified | PASS | 4457.8 |

## Summary

At m = 10^6 (`S1-A3`), the fastest certified method is `pairwise` (54.331 s) for D and none for A. On `S1-M2` (m = 1,000,001), `interior` took 70.203 s for D and 144.278 s for A. Non-PASS rows: S1-A2/A/multiplicative (CAP), S1-A3/D/multiplicative (DROPPED), S1-A3/A/pairwise (CAP), S1-A3/A/away (CAP), S1-A3/A/multiplicative (DROPPED).
