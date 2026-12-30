# P8 / L04 — Gate §341 Gap-Safe Screening + Screened vs Full Certified-Gap Cost (#2540 + A1)

## Question
Along a relaxed D-optimal sensor placement solve, how many columns does the §341 gap-safe screening rule fix (to 0 and to 1), and does solving only the free columns (§341(c)) cut the conditional certificate-stage column-matvecs needed for a certified gap $\bar{G} \le \tau$ by $\ge 2\times$ on S3?

## Inputs
- Frozen float64 CPU cases rebuilt exactly as in `reports/p8-l04-adaptive-gap/probe.py`:
  - **S2:** `U2 = randn(12, 8, seed=4041).T` ($n=8, m=12$), $k=3$, $\sigma = \sqrt{0.5}$.
  - **S3:** `G3 = randn(300, 200, seed=4042)`, `U3 = logspace(0, -6, 200).sqrt()[:, None] * G3.T` ($n=200, m=300$), $k=10$, $\sigma = 10^{-2}$.
- Gate commit: `docs/P8_GATE.md` §341 appended byte-identically (block SHA-256 `1a5e103d88d5d1d6f437644cfc09e76c24a0429de85bdada896e41d4398c73dc`, whole-file SHA-256 `0d41130919b1f238e885e4389ec137fd0033af4d4b2c2d5542dd6b36db817910`).
- Measured `probe.py` git SHA: `66b133a5adae92a801bea6e76a8c890c692a6df5` (`200` lines).
- Host: `Windows-11-10.0.26300-SP0`, CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, PyTorch `2.15.0+cpu`.
- Runtime: wall `29.8593 s`, summed CPU `232.2344 s`.

## Math Used
- §198(d) (committed) matrix-free batched-CG intersected residual/quadratic gradient intervals and Frank–Wolfe gap certificate $\bar{G}$.
- §341(a)–(c) (Part 1, committed in `docs/P8_GATE.md`): spectral sandwich $\alpha = \max(0, 1 - \sqrt{2G})$, $\beta = 1 + G + \sqrt{G^2 + 2G}$, multiplicative and additive screening rules $(Z, O)$, and reduced-problem certificate $\bar{G}_F$.
- Amendment A1 feasible repair of $w_t$ onto $w_Z = 0, w_O = 1, \sum_F v'_i = k' = k - |O|$ (with dense recomputation of $A(\tilde{w}), \Psi(\tilde{w})$ and common $\tau = 2 G_{\text{exact}}(\tilde{w}) + 10^{-8}\max(1, |\Psi(\tilde{w})|)$).

## Method
For each case, compute $w^*_{\text{ref}}$ (`tol=1e-10`) and iterates $w_t$ (`tol` $\in \{10^{-1}, 10^{-2}, 10^{-3}, 10^{-4}, 10^{-6}\}$). Evaluate `sensor_gap_bound` at `cg_tol` $\in \{10^{-4}, 10^{-6}, 10^{-8}\}$, apply §341(b) (multiplicative and additive), and verify O1. At $w_{10^{-6}}$ with the best $(Z, O)$, apply the A1 feasible repair to obtain $\tilde{w}$, recompute $A(\tilde{w}), \Psi(\tilde{w})$ densely, and compare per-column CG on all $m$ columns (full) vs free columns $F$ only (reduced) to the common target $\tau$.

## Screening Sweep (Case × Iterate × `cg_tol`)
| Case | `tol` | `cg_tol` | `G_exact(w)` | `G_bar` | `|Z|` (mult) | `|O|` (mult) | `|F|` (mult) | `|Z|` (add) | `|O|` (add) | `|F|` (add) | Screen matvecs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S2 | 0.1 | 0.0001 | 6.2279e-02 | 6.2279e-02 | 1 | 0 | 11 | 0 | 0 | 12 | 108 |
| S2 | 0.1 | 1e-06 | 6.2279e-02 | 6.2279e-02 | 1 | 0 | 11 | 0 | 0 | 12 | 108 |
| S2 | 0.1 | 1e-08 | 6.2279e-02 | 6.2279e-02 | 1 | 0 | 11 | 0 | 0 | 12 | 108 |
| S2 | 0.01 | 0.0001 | 7.4938e-03 | 7.4939e-03 | 2 | 0 | 10 | 2 | 0 | 10 | 108 |
| S2 | 0.01 | 1e-06 | 7.4938e-03 | 7.4938e-03 | 2 | 0 | 10 | 2 | 0 | 10 | 108 |
| S2 | 0.01 | 1e-08 | 7.4938e-03 | 7.4938e-03 | 2 | 0 | 10 | 2 | 0 | 10 | 108 |
| S2 | 0.001 | 0.0001 | 9.2628e-04 | 9.2638e-04 | 3 | 0 | 9 | 3 | 0 | 9 | 108 |
| S2 | 0.001 | 1e-06 | 9.2628e-04 | 9.2628e-04 | 3 | 0 | 9 | 3 | 0 | 9 | 108 |
| S2 | 0.001 | 1e-08 | 9.2628e-04 | 9.2628e-04 | 3 | 0 | 9 | 3 | 0 | 9 | 108 |
| S2 | 0.0001 | 0.0001 | 7.2389e-05 | 7.2495e-05 | 3 | 0 | 9 | 3 | 0 | 9 | 108 |
| S2 | 0.0001 | 1e-06 | 7.2389e-05 | 7.2389e-05 | 3 | 0 | 9 | 3 | 0 | 9 | 108 |
| S2 | 0.0001 | 1e-08 | 7.2389e-05 | 7.2389e-05 | 3 | 0 | 9 | 3 | 0 | 9 | 108 |
| S2 | 1e-06 | 0.0001 | 7.0339e-07 | 7.9560e-07 | 3 | 0 | 9 | 3 | 0 | 9 | 108 |
| S2 | 1e-06 | 1e-06 | 7.0339e-07 | 7.0339e-07 | 3 | 0 | 9 | 3 | 0 | 9 | 108 |
| S2 | 1e-06 | 1e-08 | 7.0339e-07 | 7.0339e-07 | 3 | 0 | 9 | 3 | 0 | 9 | 108 |
| S3 | 0.1 | 0.0001 | 9.6396e-02 | 1.0941e-01 | 0 | 0 | 300 | 0 | 0 | 300 | 141900 |
| S3 | 0.1 | 1e-06 | 9.6396e-02 | 9.6397e-02 | 0 | 0 | 300 | 0 | 0 | 300 | 218100 |
| S3 | 0.1 | 1e-08 | 9.6396e-02 | 9.6396e-02 | 0 | 0 | 300 | 0 | 0 | 300 | 285000 |
| S3 | 0.01 | 0.0001 | 9.9403e-03 | 2.4918e-02 | 0 | 0 | 300 | 0 | 0 | 300 | 142800 |
| S3 | 0.01 | 1e-06 | 9.9403e-03 | 9.9415e-03 | 0 | 0 | 300 | 0 | 0 | 300 | 217800 |
| S3 | 0.01 | 1e-08 | 9.9403e-03 | 9.9403e-03 | 0 | 0 | 300 | 0 | 0 | 300 | 286500 |
| S3 | 0.001 | 0.0001 | 9.8943e-04 | 2.2347e-02 | 0 | 0 | 300 | 0 | 0 | 300 | 140100 |
| S3 | 0.001 | 1e-06 | 9.8943e-04 | 9.9062e-04 | 0 | 0 | 300 | 0 | 0 | 300 | 218100 |
| S3 | 0.001 | 1e-08 | 9.8943e-04 | 9.8943e-04 | 0 | 0 | 300 | 0 | 0 | 300 | 285600 |
| S3 | 0.0001 | 0.0001 | 9.8461e-05 | 2.1082e-02 | 0 | 0 | 300 | 0 | 0 | 300 | 142200 |
| S3 | 0.0001 | 1e-06 | 9.8461e-05 | 9.9432e-05 | 0 | 0 | 300 | 0 | 0 | 300 | 216000 |
| S3 | 0.0001 | 1e-08 | 9.8461e-05 | 9.8461e-05 | 0 | 0 | 300 | 0 | 0 | 300 | 285300 |
| S3 | 1e-06 | 0.0001 | 9.7896e-07 | 2.0977e-02 | 0 | 0 | 300 | 0 | 0 | 300 | 140100 |
| S3 | 1e-06 | 1e-06 | 9.7896e-07 | 2.3710e-06 | 0 | 0 | 300 | 0 | 0 | 300 | 217800 |
| S3 | 1e-06 | 1e-08 | 9.7896e-07 | 9.7904e-07 | 0 | 0 | 300 | 0 | 0 | 300 | 285000 |

## Certificate Stage (`w_tilde` from `w_{1e-6}`, common `tau`)
| Case | `m` | `|Z|` | `|O|` | `|F|` | `k'` | Pre-repair dev | `tau` | Full matvecs | Reduced matvecs | Conditional cert-stage ratio (red/full) | Screening matvecs | Combined (screen + red) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S2 | 12 | 3 | 0 | 9 | 3 | 0.000e+00 | 1.5421e-06 | 108 | 81 | 0.7500 | 108 | 189 |
| S3 | 300 | 0 | 0 | 300 | 10 | 0.000e+00 | 1.1267e-05 | 223500 | 223500 | 1.0000 | 140100 | 363600 |

## Oracles
- **O1 (safety):** PASS (`O1=True`, 0 wrong zero/one fixes across all cases, iterates, `cg_tol`, both multiplicative and additive rules).
- **O2 (exact Fraction, §341(d)):** PASS (`O2=True`; $A = 19/2$, gap $= 1/19$, $\alpha = 0.675557 > 2/3$, $\beta = 1.381316 < 3/2$, all 3 coordinates fixed).
- **O3 (reduced problem optimum):** PASS (`O3=True`; S2 abs err `0.000e+00`, S3 abs err `3.979e-12`).
- **O4 (reduced certificate validity):** PASS (`O4=True`, `0` violations across all recorded CG iterations).
- **O5 (exact Fraction, A1 repair):** PASS (`O5=True`; $A = 1797/100$, gap $= 1/599$, $O=[1]$, $Z=[5]$; proportional rescale `['200/199', '198/199', '0']` infeasible (`prop_infeasible=True`); A1 repair `['1', '100/101', '1/101']`).

## Claims Classification
- **PROVED:** §341(a)–(c) gap-safe screening and reduced-problem certificate validity in exact arithmetic; A1 repair preserves $w \in [0, 1]^m$, $\sum w_i = k$, $w_Z = 0$, $w_O = 1$.
- **OBSERVED:** On S2 ($m=12$), §341(b) fixes 1 column at `tol=1e-1` (`G_bar = 6.2279e-02`) and saturates at `|Z|+|O| = 3` (`< m/2 = 6`) from `tol=1e-3` through `tol=1e-6`, giving conditional certificate-stage ratio `0.7500` (`81/108`; screening cost `108`, combined `189`). On S3 ($m=300$), §341(b) fixes `0` columns at every tested iterate and `cg_tol` down to `tol=1e-6` (`G_bar = 9.7904e-07`), giving conditional certificate-stage ratio `1.0000` (`223500/223500`; screening cost `140100`, combined `363600`).
- **CONDITIONAL:** All numerical screening, CG certificates, and O1/O3/O4 checks are executed in IEEE float64 without outward rounding.

## Decision
- **NO-GO** — S3 conditional certificate-stage reduced/full column-matvec ratio is `1.0000` (`> 0.5`), with O1–O5 PASS.
- **Screening threshold diagnostic:** On S3, `|Z| + |O| = 0` at every tested iterate down to `tol = 1e-6` (`G_bar = 9.7904e-07`), so neither the first fixed column nor `|Z| + |O| >= m/2 = 150` is reached within the tested tolerance range (`tol >= 1e-6`). On S2, 1 column is fixed at `tol = 1e-1` (`G_bar = 6.2279e-02`), saturating at `3 < 6 = m/2`.

## Next Question
Whether away-step/pairwise iterates reach a smaller $\bar{G}$ faster (or whether S3's relaxed optimum gradient clustering prevents gap-safe screening from fixing $\ge m/2$ columns even at much tighter $\bar{G}$).
