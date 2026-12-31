# P8 / L04 — Screen-and-Shrink (§341(c)/§351) vs Full Frank–Wolfe on S4 (#2598)

## Question
On the sparse relaxed optimum S4 ($n = 50$, $m = 300$, $k = 10$, $\sigma = 1$, $|Z^*| = 220$, $|O^*| = 0$), does staged screen-and-shrink (solve to $\tau$, screen via `sensor_gap_bound(..., screen=True)`, drop certified zeros, continue on the reduced problem) reach a certified gap $\le 10^{-8}$ in less total work than solving the full problem directly?

## Inputs & Environment
- **Instance:** S4 (`seed = 4043`, $n = 50$, $m = 300$, `torch.logspace(0, -1, 300)` permuted by the same generator, $k = 10$, $\sigma = 1$, $K = U^\top U$).
- **Library calls only:** `sensor_placement(K, 10, sigma=1.0, tol=...)` and `sensor_gap_bound(U, w, 10, sigma=1.0, screen=True)`.
- **Measured `probe.py` git SHA:** `60c8b2f1a20c6308dd423d1188c8f09a59b72bb7` (clean tree; 154 lines $\le 180$).
- **Host:** `Windows-11-10.0.26300-SP0`, CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, `OMP_NUM_THREADS=1`, torch threads `1`, Python `3.14.6`, torch `2.15.0+cpu`.
- **Total runtime:** wall `2.6007 s`, summed CPU `2.4688 s` ($\le 30$ min cap; median of 5 repeats).

## Method
- **(Full):** `sensor_placement(K, 10, sigma=1.0, tol=1e-8)`.
- **(Shrink):** stage tolerances $\tau \in (10^{-1}, 10^{-2}, 10^{-4}, 10^{-8})$; at each stage solve `sensor_placement(K[F][:, F], 10, sigma=1.0, tol=tau)`, screen with `sensor_gap_bound(U[:, F], w_F, 10, sigma=1.0, screen=True)`, and drop `fixed_zero` columns from $F$ (provided $|F| - |\text{fixed\_zero}| > k$ and `fixed_one` is empty). By §341(c), the final stage gap is a gap for the full problem.

## Results

### Pipeline comparison (median of 5 repeats, `OMP_NUM_THREADS=1`)

| Pipeline | Total FW iters | Final |F| | Wall med (s) | CPU sum (5 reps, s) | Final FW gap | Dense Ψ | Ratio vs Full (wall / iters) |
|---|---:|---:|---:|---:|---:|---:|---|
| Full | 557 | 300 | 0.182671 | 0.890625 | 9.442e-09 | 83.358441990773 | 1.0000 / 1.0000 |
| Shrink | 1053 | 80 | 0.313496 | 1.531250 | 9.989e-09 | 83.358441990773 | 1.7162 / 1.8905 |

- **Any `fixed_one` triggered:** `False` (0 fixed ones at every stage; `220` columns dropped in total, reaching final `|F| = 80`).

### Per-stage breakdown of (Shrink) (median wall over 5 repeats)

| Stage τ | |F| in | FW iters | Solve wall (s) | Screen wall (s) | FW gap | Screen gap | fixed_zero | fixed_one | Dropped | |F| out |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e-01 | 300 | 279 | 0.093043 | 0.030275 | 9.909e-02 | 9.909e-02 | 149 | 0 | 149 | 151 |
| 1e-02 | 151 | 188 | 0.041695 | 0.011895 | 9.467e-03 | 9.467e-03 | 43 | 0 | 43 | 108 |
| 1e-04 | 108 | 233 | 0.046386 | 0.008576 | 9.939e-05 | 9.939e-05 | 26 | 0 | 26 | 82 |
| 1e-08 | 82 | 353 | 0.068553 | 0.008165 | 9.989e-09 | 9.989e-09 | 2 | 0 | 2 | 80 |

## Oracles (O1–O2)
- **O1 (safety — every dropped column has $w_i \le 10^{-6}$ in Full):** **PASS** (`max w_full[dropped] = 0.000e+00`).
- **O2 (value — $|\Psi_{\text{shrink}} - \Psi_{\text{full}}| \le 10^{-8} \max(1, |\Psi_{\text{full}}|)$):** **PASS** (`|ΔΨ| = 1.421e-14`).

## Claims Classification
- **PROVED:** §341(c) / §351 reduced-problem equivalence when dropping certified zeros.
- **OBSERVED:** On S4, (Shrink) drops all 220 zeros (`|F|: 300 -> 80`) with 0 safety violations and `|ΔΨ| = 1.42e-14`, but uses `1.8905×` total FW iterations (`1053` vs `557`) and `1.7162×` median wall time (`0.3135 s` vs `0.1827 s`), because cold-starting `sensor_placement` at each stage repeats FW iterations and each screening CG solve adds overhead.
- **CONDITIONAL:** `sensor_placement` gaps and `sensor_gap_bound` screens are float64 (not outward-rounded interval certificates), so the certificate is CONDITIONAL.

## Decision
- **Pre-registered verdict:** **`SHRINK-NO-GO`** — wall ratio `1.7162 > 0.9` (host-independent FW iteration ratio `1.8905`), with O1–O2 **PASS**.

## Next Question
`SHRINK-NO-GO` under cold-started staged restarts means screening stays a post-hoc certificate (no `sensor_placement(screen_every=...)` unless in-loop warm-started screening without CG overhead is motivated on much larger $m$).
