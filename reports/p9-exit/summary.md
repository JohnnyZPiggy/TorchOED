# P9 exit — continuum D-efficiency certificates

Baseline main `14a946afcf7262865283fdb55a00aa0dc5e96aad`; AMD Ryzen 7 4800H; Python 3.14.6; torch 2.15.0+cpu; one CPU thread. Run `python reports/p9-exit/run.py` from the repository root with TorchOED importable.

Both routines use log subdivision and tolerance 1e-6. The table compares the certificate bounds with the fixed §231 and §235 reference values. Bounds are evaluated in float64.

| Model | Interval | Leaves | Lower | Upper | Reference | Verdict |
|---|---|---:|---:|---:|---:|---|
| Michaelis–Menten | [1, 10] | 16 | 0.977989958926842 | 0.977990429626227 | 0.977990429626227 | MATCH |
| Michaelis–Menten | [0.1, 1] | 20 | 0.839247766660491 | 0.839248108154533 | 0.839248108154533 | MATCH |
| Michaelis–Menten | [0.1, 10] | 52 | 0.794549490863919 | 0.794550302225657 | 0.794550302225656 | MATCH |
| Exponential decay | [1, 5] | 77 | 0.787540046639997 | 0.787540590680549 | 0.787540590680549 | MATCH |
| Exponential decay | [1, 20] | 317 | 0.690910866966482 | 0.690911796668887 | 0.690911796668888 | MATCH |
| Exponential decay | [0.5, 4] | 32 | 0.778658058845006 | 0.778658996106870 | 0.778658996106870 | MATCH |

## Previously merged P9 evidence

| Evidence | Recorded result |
|---|---|
| [ICAOD 1.0.2 Michaelis–Menten](../p9-icaod-mm/summary.md), [PR #1662](https://github.com/JohnnyZPiggy/TorchOED/pull/1662) | 2/2 MATCH. |
| [§231 Michaelis–Menten finite-scenario reproduction](../p9-mm-maximin-exit/summary.md), [PR #1654](https://github.com/JohnnyZPiggy/TorchOED/pull/1654) | 2/3 MATCH. |
| [§235 exponential-decay reproduction](../p9-expdecay-maximin-exit/summary.md), [PR #1671](https://github.com/JohnnyZPiggy/TorchOED/pull/1671) | 0/6 MATCH as measured. Finite-scenario calls were budget-limited; box runs did not certify the continuum. |
| §210/§232 regret, [PR #1489](https://github.com/JohnnyZPiggy/TorchOED/pull/1489) and [PR #1665](https://github.com/JohnnyZPiggy/TorchOED/pull/1665) | Five focused tests passed in each PR. The §232 report records a §210 additive gap of 5.52635e-8, below 1e-6. |
| §212 Wasserstein, [PR #1529](https://github.com/JohnnyZPiggy/TorchOED/pull/1529) | The §212 exponential-decay oracle records gaps 0.001593 at epsilon 0 and 0.007585 at epsilon .25, with different declared iteration budgets. |
| §225 Wasserstein game, [PR #1582](https://github.com/JohnnyZPiggy/TorchOED/pull/1582) | The §225 oracle, O(1/T) rate and certificate-validity tests ran in 24.77 s. |
| §194 KL, [PR #1384](https://github.com/JohnnyZPiggy/TorchOED/pull/1384) | Exact KL-ball example and 50-instance oracle, with Michaelis–Menten certificate and agreement checks at rho .01 and .1. |

Solver speed remains open in [Math #1659](https://github.com/JohnnyZPiggy/TorchOED/issues/1659).

P9 exit claim: published/closed-form minimax references certified (6/6).
