# P8/L04 — §355 KKT-margin prediction vs actual §346(A) zero-fixes on S4 (#2614)

## Question
On the sparse relaxed optimum S4 (`n = 50, m = 300, k = 10, sigma = 1`), how close is the §355 a-priori KKT-margin count lower bound `N_pred(G)` to the actual §346(A) pairwise zero-fix count, and how much of the gap comes from the certified Frank-Wolfe gap `G_bar` versus `psi_i` discarding angle information?

## Inputs & Method
- Instance S4 (seed `4043`): `n = 50`, `m = 300`, `k = 10`, `sigma = 1.0`, `cg_tol = 1e-06`, matching `reports/p8-l04-sparse-relaxed-screening/probe.py`.
- Optimum `w*` (`tol = 1e-10`): `Psi(w*) = 83.358442`, `gap_star = 9.980e-11`, `tau* = 3.652015`, `g_max = 3.652015`.
- Zeros (`w*_i <= 1e-9`): `220` total; `220` counted (`mu_i > 1e-6`), `0` excluded.
- Iterates: the 5 tolerances in `ITER_TOLS` from `reports/p8-l04-gap-safe-screening/probe.py` (`0.1, 0.01, 0.001, 1e-4, 1e-6`); `G_bar = sensor_gap_bound(U, w_t, k, sigma=1.0, cg_tol=1e-6)["gap"]`; `exact_gap = max(0, Psi(w*) - Psi(w_t))`.
- Actual counts: §346(A) via `pairwise_from_box` imported from `reports/p8-l04-pairwise-screening/probe.py` (dense `p, q, h` at `w_t`).
- `psi_i = min(d_i^2 / (2(1 + d_i)), H(r_i)/2)` with `d_i = mu_i / (4 g_max)`, `r_i = 1 + 3 mu_i / (8 g_max)`.
- `psi_angle_i` (**OBSERVED (grid minimum, not a certified box minimum)**): replaces `H(r_i)` with `min_{j in top-k} H(min_box R_ij)`, where `min_box R_ij` is evaluated by a vectorised `21 x 201 x 21` torch grid (endpoints included) over `p in [p*/(1+d), p*/(1-d)]`, `q in [q*/(1+d), q*/(1-d)]`, `|h| in [max(0, |h*| - h_rad), |h*| + h_rad]`, keeping only points with `h^2 < pq` and `q > p` (`R = 1` otherwise, so `H = 0`).

## KKT Margin (`mu`) Distribution
- `min(mu) = 0.014846` (`min(mu/g_max) = 0.004065`)
- `median(mu) = 2.991759` (`median(mu/g_max) = 0.819208`)
- `max(mu) = 3.565993`
- Fraction with `mu / g_max < 1e-2`: `0.004545` (`1/220`)

## Per-Iterate Results (OBSERVED)
`N_pred_ang` is **OBSERVED (grid minimum, not a certified box minimum)**.

| `tol` | `G_bar` | `exact_gap` | `N_pred(G_bar)` | `N_pred_ang(G_bar)` | `actual_A(G_bar)` | `pred/act (G_bar)` | `ang/act (G_bar)` | `N_pred(exact)` | `N_pred_ang(exact)` | `actual_A(exact)` | `pred/act (exact)` | `ang/act (exact)` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.1` | `9.908837e-02` | `8.051250e-05` | 0 | 0 | 178 | 0.0000 | 0.0000 | 215 | 217 | 218 | 0.9862 | 0.9954 |
| `0.01` | `9.941304e-03` | `9.297513e-07` | 85 | 154 | 197 | 0.4315 | 0.7817 | 219 | 219 | 220 | 0.9955 | 0.9955 |
| `0.001` | `9.860224e-04` | `1.285703e-08` | 192 | 197 | 216 | 0.8889 | 0.9120 | 220 | 220 | 220 | 1.0000 | 1.0000 |
| `0.0001` | `9.808949e-05` | `2.002878e-10` | 214 | 216 | 218 | 0.9817 | 0.9908 | 220 | 220 | 220 | 1.0000 | 1.0000 |
| `1e-06` | `9.742320e-07` | `0.000000e+00` | 219 | 219 | 220 | 0.9955 | 0.9955 | 220 | 220 | 273 | 0.8059 | 0.8059 |

Note: the `tol = 1e-6` `actual_A(exact)` value is **host-dependent** (Windows `273`, Architect Linux `220`), because `exact_gap` is clamped to `0` below `Psi(w*)`'s `1e-10` accuracy. The row is not evidence.

## Oracles
- **O1 (§355(c) containment):** **PASS** (`0` violations for `N_pred`; `0` violations for `N_pred_angle` (OBSERVED grid minimum) across both `G_bar` and `exact_gap` at all iterates).
- **O2 (§355(a) at `w*` with `G = G_i/2`):** **PASS** (`220/220` counted zeros fixed).
- **O3 (#2587 reproduction at `G_bar`):** **PASS** (`0` diffs; reproduces `178/197/216/218/220`).

## Epistemic Labels
- **PROVED:** §355(a)-(c) lower-bound guarantee `N_pred(G) <= actual_A(G)` in exact arithmetic (`docs/P8_GATE.md` §355).
- **OBSERVED:** All counts, ratios, margins, and O1-O3 checks on S4 (`seed = 4043`) in float64 on this host; `N_pred_angle` is **OBSERVED (grid minimum, not a certified box minimum)** on the `21 x 201 x 21` §355(b) box grid.
- **CONDITIONAL:** Float64 execution without outward rounding; `N_pred_angle` uses a finite grid minimum over the §355(b) box at `d_i = mu_i / (4 g_max)`.

## Decision & Next Question
- **Decision:** **`LOOSE`** (pre-registered rule at `G_bar`: at `tol = 0.1`, `actual_A(G_bar) = 178 >= 20`, while `N_pred(G_bar) = 0` and `N_pred_angle(G_bar) = 0`, both `< 0.5 * 178` because `d_i <= 1/4` caps `psi_i <= 1/40 = 0.025 < G_bar = 0.0991`).
- **Decomposition (OBSERVED):** At `exact_gap`, `N_pred(exact) / actual_A(exact)` is already `0.9862` (`215/218`) at `tol = 0.1` and `0.9955` (`219/220`) at `tol = 0.01`, whereas at `G_bar` (`tol = 0.01`) adding the `21 x 201 x 21` grid-minimum angle bound (`N_pred_angle`, OBSERVED) raises the ratio from `0.4315` (`85/197`) to `0.7817` (`154/197`). The dominant bottleneck at early iterates is the Frank-Wolfe gap certificate `G_bar` being `1230.7x` larger than the exact suboptimality gap at `tol = 0.1`.
- **Next question unlocked (`LOOSE`):** The bottleneck is the gap certificate, not the screening rule.

## Provenance
- `probe.py` commit SHA (clean tree): `d63b387bd1cd90b512cea4d32a7cddc9eadb1467`
- Host: `Windows-11-10.0.26300-SP0` · `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`
- Python `3.14.6` · PyTorch `2.15.0+cpu`
- Seed: `4043`
- Runtime: wall `4.7586 s`, summed CPU `37.75 s`
