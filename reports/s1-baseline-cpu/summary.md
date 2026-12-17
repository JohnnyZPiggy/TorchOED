# Phase S S1 / RQ3: Same-Host CPU Baseline on Frozen S1 Cases (Issue #2086)

- **CPU:** AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD (16 logical cores; 1 thread per row)
- **Python / PyTorch:** 3.14.6 / 2.15.0+cpu
- **Library SHA:** `bf60bb4e3f00e78cfb88ffbf3e5a5da9ea30369b`
- **Total wall time:** 2201.16 s

| Case | Criterion | Method | Wall (s) | Iters | Certificate | Reason | Status | Peak RSS (MiB) |
|---|---|---|---:|---:|---:|---|---|---:|
| S1-A1 | D | pairwise | 1.169 | 1173 | 0.99999912 |  | PASS | nan |
| S1-A1 | D | away | 1.563 | 2283 | 0.99999905 |  | PASS | nan |
| S1-A1 | D | multiplicative | 4.932 | 4517 | 0.99999900 |  | PASS | nan |
| S1-A1 | A | pairwise | 5.883 | 2781 | 0.99999902 |  | PASS | nan |
| S1-A1 | A | away | 5.354 | 4209 | 0.99999905 |  | PASS | nan |
| S1-A1 | A | multiplicative | 8.565 | 4000 | 0.99999900 |  | PASS | nan |
| S1-A2 | D | pairwise | 7.955 | 1613 | 0.99999901 |  | PASS | nan |
| S1-A2 | D | away | 12.391 | 3098 | 0.99999907 |  | PASS | nan |
| S1-A2 | D | multiplicative | 153.695 | 7212 | 0.99999900 |  | PASS | nan |
| S1-A2 | A | pairwise | 52.202 | 2305 | 0.99999908 |  | PASS | nan |
| S1-A2 | A | away | 45.086 | 3722 | 0.99999905 |  | PASS | nan |
| S1-A2 | A | multiplicative | 300.014 | - | - | timeout | CAP | - |
| S1-A3 | D | pairwise | 63.915 | 1128 | 0.99999909 |  | PASS | nan |
| S1-A3 | D | away | 95.266 | 2377 | 0.99999902 |  | PASS | nan |
| S1-A3 | D | multiplicative | 300.024 | - | - | timeout | CAP | - |
| S1-A3 | A | pairwise | 300.028 | - | - | timeout | CAP | - |
| S1-A3 | A | away | 300.039 | - | - | timeout | CAP | - |
| S1-A3 | A | multiplicative | 300.028 | - | - | timeout | CAP | - |
| S1-M1 | D | interior | 4.866 | 61 | 0.99999971 | certified | PASS | nan |
| S1-M1 | A | interior | 14.946 | 118 | 0.99999985 | certified | PASS | nan |
| S1-M2 | D | interior | 41.043 | 106 | 0.99999975 | certified | PASS | nan |
| S1-M2 | A | interior | 111.083 | 109 | 0.99999949 | certified | PASS | nan |

## Summary

At m = 10^6 (`S1-A3`), the fastest certified method is `pairwise` (63.915 s) for D and none for A. On `S1-M2` (m = 1,000,001), `interior` achieved `interior` (41.043 s) for D and `interior` (111.083 s) for A. CAP or non-PASS rows: S1-A2/A/multiplicative (CAP), S1-A3/D/multiplicative (CAP), S1-A3/A/pairwise (CAP), S1-A3/A/away (CAP), S1-A3/A/multiplicative (CAP).
