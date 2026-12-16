# Week 25 Frozen Held-Out H69–H70 (#2001)

- **Library SHA:** `4c9fb316e2f17324cc667d2a78c3aa0d19643199` · **Verdict:** **2/2 MATCH** (run once, as-is, no tuning)
- **Command:** `python reports/w25-heldout/run.py` (`0.1164 s`, 1 thread, AMD Ryzen 7 4800H, Python `3.14.6`, PyTorch `2.15.0+cpu`)

| Case | API (defaults) | Metric | Threshold | Verdict | Certificate | Iterations | Converged | Sum(w) | Min(w) | Seconds |
|---|---|---:|---:|---|---:|---:|---|---:|---:|---:|
| H69 | `nig_node_posterior` + `effect_posterior` | `4.48e-16` | `<= 1e-12` | **MATCH** | — | — | — | — | — | `0.0017` |
| H70 | `measurement_allocation(fishers, "A")` | `1.0000000000` | `>= 0.999999` | **MATCH** | `1.0000000000` | 1 | `True` | `1.000000` | `0.324659` | `0.0032` |

- **H69 details:** Node 2 (`H = 11.25`, `m = 1.3333333333333333`, `A = 7.0`, `B = 5.0`, `V = 0.07407407407407408`); Node 3 (`H = 29.25`, `m = 0.6495726495726495`, `A = 8.0`, `B = 6.82905982905983`, `V = 0.03335316155828976`); `E θ = 0.8660968660968660` (ref `304/351`), `Var θ = 0.09302027155778347` (ref `240664/2587221`).
- **H70 details:** `weights = (0.33266262468653623, 0.3426781163875329, 0.32465925892593084)`; `tr M(w_T)⁻¹ = 13.30599279521344` vs `A* = 13.30599279521344` via dense float64 `torch.linalg.inv`; `efficiency_bound = 0.9999999999999998` in `1` iteration (`min_weight = 0.32465925892593084 >= 0`).
- **Notes:** Both cases called with public defaults and only the arguments fixed in `docs/WEEK_GOAL.md` (H70 depolarizing Kraus operators applied via `torchoed.quantum.apply_channel`).
