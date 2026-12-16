# P3 `_maximin_interior` stall diagnosis (#2015)

Library `4c9fb316e2f1`; CPU AMD Ryzen 7 4800H (1 thread), Python 3.14.6, torch 2.15.0+cpu, wall 643.5 s; `.venv\Scripts\python.exe reports/p3-interior-stall-diagnosis/run.py`.

| it | (2,100,1) rb / mu / ap,ad / wmin / n12 / cond / lam | (2,1000,1) rb / mu / ap,ad / wmin / n12 / cond / lam | (2,1000,2) rb / mu / ap,ad / wmin / n12 / cond / lam |
|---:|---|---|---|
| 0 | 0.63958612 / 1.1e-2 / .94,.81 / 1e-2 / 0 / 5.3e1 / [.50,.50] | 0.63434436 / 1.1e-3 / .93,.80 / 1e-3 / 0 / 5.3e1 / [.50,.50] | 0.85621483 / 1.1e-3 / .91,.88 / 1e-3 / 0 / 4.9e1 / [.50,.50] |
| 25 | 0.99999726 / 1.0e-25 / 1.0,.59 / 3e-25 / 96 / 8.5e37 / [.48,.52] | 0.99999294 / 6.0e-23 / .01,.24 / 7e-24 / 997 / 5.7e35 / [.49,.51] | 0.99999304 / 3.3e-25 / .99,1.0 / 6e-25 / 997 / 2.1e34 / [.50,.51] |
| 50 | 0.99999739 / 1.9e-55 / .99,.99 / 5e-56 / 96 / 2.4e97 / [.48,.52] | 0.99999459 / 7.3e-14 / 1.0,.08 / 1e-13 / 733 / 4.2e20 / [.49,.51] | 0.99999328 / 2.7e-39 / .02,.08 / 9e-42 / 997 / 3.3e67 / [.50,.51] |
| 75 | 0.99999739 / 1.9e-105 / .99,.99 / 5e-106 / 96 / 2.4e157 / [.48,.52] | 0.99999644 / 4.6e-15 / 1.0,.02 / 2e-14 / 868 / 3.8e21 / [.50,.50] | 0.99999186 / 3.4e-56 / .33,.05 / 5e-57 / 997 / 7.1e96 / [.50,.50] |
| 100 | 0.99999738 / 1.9e-155 / .99,.99 / 5e-156 / 96 / inf / [.48,.52] | 0.99999722 / 6.3e-24 / 1.0,.13 / 5e-23 / 997 / 9.2e34 / [.50,.50] | 0.99997848 / 1.1e-47 / .97,.99 / 5e-50 / 997 / 1.9e85 / [.49,.51] |
| 125 | 0.99999739 / 1.9e-205 / .99,.99 / 5e-206 / 96 / inf / [.48,.52] | 0.99999648 / 1.2e-24 / .00,.00 / 9e-25 / 997 / 7.6e37 / [.50,.50] | 0.99999260 / 6.6e-45 / 1.0,1.0 / 3e-45 / 997 / 3.2e74 / [.50,.51] |
| 150 | 0.99999739 / 1.9e-255 / .99,.99 / 5e-256 / 96 / inf / [.48,.52] | 0.99999733 / 1.7e-18 / .99,.99 / 7e-18 / 994 / 7.8e27 / [.50,.50] | 0.99999189 / 2.8e-65 / .98,.99 / 7e-66 / 997 / 1.9e116 / [.50,.50] |
| 175 | 0.99999739 / 1.9e-305 / .99,.99 / 5e-306 / 96 / inf / [.48,.52] | 0.99999732 / 4.3e-27 / .99,.99 / 2e-26 / 997 / 9.4e38 / [.50,.50] | 0.99999105 / 1.8e-58 / .05,.04 / 7e-60 / 997 / 7.7e103 / [.50,.50] |
| last | 177: 0.99999739 (numerical, mu=1.9e-309, cert=0.99999739) | 200: 0.99999650 (max_iter, best 0.99999735, cert=0.99999735) | 200: 0.99999270 (max_iter, best 0.99999356, cert=0.99999356) |

**Cause:** The stall is a **local-optimum accuracy floor** from `_maximin_locals`, not a failure of `_maximin_interior` to optimise the maximin problem.
In all three cells, the default local solver hits `local_max_iter=100_000` with `min(local_bounds)` = `0.99999739`, `0.99999735`, and `0.99999356` — all below `1 - tol = 0.999999` and matching the stalled `ratio_bound` (and `maximin_certificate`) to 8 decimal places.
`_maximin_interior` already reaches that ceiling by iteration 10–15 (`mu` = 1.6e-14 to 5.4e-22, `rp` ≤ 1.9e-12), then continues driving `mu` and off-support weights toward underflow (`cond -> inf`) until `numerical` (it 177) or `max_iter` (it 200).
Variation (a) (`local_tol=1e-12`) does **not** certify: `_maximin_locals` still hits `local_max_iter=100_000` at the exact same `local_bounds`, yielding identical stalls (`numerical@177`, `max_iter@200`, `max_iter@200`).
Variation (b) (rounded restart, `|S|` = 4, 3, 4) does **not** certify either: all three hit `numerical@154` at the exact same `ratio_bound` ceiling.
