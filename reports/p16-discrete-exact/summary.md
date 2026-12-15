# P16 W95 Surrogate vs Exact Graph Information on Small Discrete Causal Models (#1936)

Environment: `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD` (AMD Ryzen 7 4800H), Python `3.14.6`, PyTorch `2.15.0+cpu`, 1 thread, float64.
Command: `.venv\Scripts\python.exe reports/p16-discrete-exact/run.py` (wall time `60.66 s`, 100 replicates `seeds 1600..1699`, 6 binary 3-node graphs, uniform prior, targets `∅, {0}, {1}, {2}`).

| Costs | Budget | Status | Allocs | Surrogate `I/I*` (mean [min, max]) | Best hit | Obs `I/I*` (mean [min, max]) | Random `I/I*` (mean [min, max]) | `L/I` (mean [min, max]) | Certified `loss` (mean [min, max]) |
|---|---:|---|---:|---|---:|---|---|---|---|
| `(1,1,1,1)` | 4 | PASS | 35 | `0.9989` `[0.9785, 1.0000]` | 82/100 | `0.5479` `[0.1614, 0.9368]` | `0.7383` `[0.4156, 0.9764]` | `0.5331` `[0.4995, 0.6415]` | `7.24e-7` `[0, 2.24e-5]` |
| `(1,1,1,1)` | 6 | PASS | 84 | `0.9973` `[0.9633, 1.0000]` | 76/100 | `0.5504` `[0.1636, 0.9103]` | `0.7492` `[0.4202, 0.9751]` | `0.5472` `[0.5004, 0.6988]` | `3.21e-6` `[0, 6.56e-5]` |
| `(1,1,1,1)` | 8 | NOT_RUN | 165 | — (`max_count_vectors = 1 679 616 > 10⁶`) | — | — | — | — | — |
| `(1,2,2,2)` | 4 | PASS | 10 | `0.9990` `[0.9736, 1.0000]` | 93/100 | `0.8668` `[0.3013, 1.0000]` | `0.7204` `[0.4506, 0.8816]` | `0.5172` `[0.4971, 0.5745]` | `3.31e-6` `[0, 1.82e-4]` |
| `(1,2,2,2)` | 6 | PASS | 20 | `0.9993` `[0.9698, 1.0000]` | 92/100 | `0.8659` `[0.3189, 1.0000]` | `0.7303` `[0.4531, 0.8841]` | `0.5268` `[0.4990, 0.6094]` | `2.46e-6` `[0, 1.72e-4]` |
| `(1,2,2,2)` | 8 | PASS | 35 | `0.9986` `[0.9682, 1.0000]` | 86/100 | `0.8644` `[0.3206, 1.0000]` | `0.7392` `[0.4556, 0.8836]` | `0.5362` `[0.4995, 0.6415]` | `5.84e-6` `[0, 2.98e-4]` |

## Findings

1. Across all five feasible cells (500 replicate-cell instances), the Bhattacharyya surrogate allocation achieves mean exact information ratio `0.9973` to `0.9993` and selects the exact optimum in `76%` to `93%` of replicates, far above all-observational (`0.548`–`0.550` at equal costs; `0.864`–`0.867` at 2:1 cost) and uniform random allocation (`0.720`–`0.749`).
2. Cell `(1,1,1,1)` with `C = 8` is recorded `NOT_RUN` because `(2,2,2,2)` requires `1 679 616` count vectors, exceeding the `10⁶` protocol cap.
3. The surrogate `L` stays at `0.497` to `0.699` of exact `I(G; D)` (`L/I` mean `0.517`–`0.547`), confirming that `L` is a loose lower bound in magnitude even when its argmax tracks `I` closely.
4. A zero certified surrogate rounding `loss` (`loss = 0`) does **not** guarantee that exact mutual information `I(G; D)` is maximal, because `loss` bounds distance only to the best integer allocation for the surrogate `L`, not for `I`.
5. The worst exact-information ratio observed is `0.9633` on replicate `58` (`costs=(1,1,1,1)`, `C=6`), where the surrogate chooses `[0, 6, 0, 0]` (`I = 0.3132`, certified surrogate `loss = 1.77e-5`) while the exact optimum is `[0, 4, 2, 0]` (`I = 0.3252`).
