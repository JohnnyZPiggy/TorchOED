# #1253 `e_optimal_design` CPU scaling (§177)
Base `65d812a9592c4cb89d27b394360945f20cbebf66` | AMD Ryzen 7 4800H with Radeon Graphics | Python 3.14.6 | torch 2.15.0+cpu | threads=4 | `tol=1e-3`, `max_iter=50_000` | total 271.383 s

| d | N | iterations | seconds | efficiency_bound | reason | oracle |
|---:|---:|---:|---:|---:|---|---|
| 2 | 101 | 48439 | 32.056 | 0.999000 | certified | PASS |
| 2 | 1001 | 50000 | 46.513 | 0.997850 | max_iter | PASS |
| 3 | 101 | 50000 | 34.055 | 0.995506 | max_iter | value<=upper |
| 3 | 1001 | 50000 | 49.661 | 0.987658 | max_iter | value<=upper |
| 4 | 101 | 50000 | 41.921 | 0.977724 | max_iter | value<=upper |
| 4 | 1001 | 50000 | 67.175 | 0.931982 | max_iter | value<=upper |

## Run 1 (200 000 cap, stopped at the 30-min limit)
Measured as-is on base `ff296f0e` (same host/versions/threads, `tol=1e-3`, `max_iter=200_000`; not re-run):
| d | N | iterations | seconds | efficiency_bound | reason | oracle |
|---:|---:|---:|---:|---:|---|---|
| 2 | 101 | 48439 | 31.765 | 0.999000 | certified | PASS |
| 2 | 1001 | 106000 | 97.456 | 0.999000 | certified | PASS |
| 2 | 10001 | 200000 | 811.429 | 0.998217 | max_iter | PASS |
| 3 | 101 | 200000 | 135.543 | 0.998875 | max_iter | value<=upper |
| 3 | 1001 | 200000 | 195.517 | 0.996956 | max_iter | value<=upper |

- Scaling (as measured): only d=2, N=101 certifies within 50_000 iterations (48_439, 32.1 s); larger N or d hits the 50_000 cap with lower certified efficiency (0.931982 at d=4, N=1001, 67.2 s), and Run 1 needed 106_000 iterations at d=2, N=1001 while d>=3 hit 200_000.
- Averaged weights: averaged extragradient weights include early iterates, leaving 7–77 weights > 1e-3 across the 6 rows.
- Oracle: d=2 checks V=1/5 (`value <= 0.2 + 1e-12 <= upper + 1e-12`, PASS on all d=2 rows); d=3, 4 have no closed-form oracle and check only `value <= upper`.
- Next change to try: adaptive step rule (or entropic mirror-prox) for §177 to reduce iterations at larger N and p.
