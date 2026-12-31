# P8 / L04: §341 and §346 Safe Screening on a Sparse Relaxed Optimum (S4, #2583)

## Question
On an instance whose relaxed D-optimal sensor weights are sparse (S4: 220/300 zeros), how many of the zero weights do §341 (per-column) and §346 (B) (pairwise, interval Gram from the CG iterate) certify along the Frank–Wolfe path, and does pairwise screening add materially (≥ 30 columns) over per-column screening?

## Inputs
- **Instance:** `S4` (`n = 50`, `m = 300`, `k = 10`, `σ = 1.0`, seed `4043`): `U = G * sc` with `G ~ N(0, 1)` (`50 × 300`, `float64`) and permuted `logspace(0, -1, 300)` column scales.
- **Reference optimum `w*`:** `sensor_placement(U.T @ U, k=10, sigma=1.0, tol=1e-10)`, `Ψ* = 83.358442`, `gap_star = 9.980e-11`, `|Z*| = 220` (`w*_i ≤ 1e-6`), `|O*| = 0` (`w*_i ≥ 1 - 1e-6`).
- **Measured code:** `reports/p8-l04-sparse-relaxed-screening/probe.py` at git SHA `34d9abab44226bc88cbfcb418446208b9c3a7aad`.
- **Host & runtime:** `Windows-11-10.0.26300-SP0` / `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, torch `2.15.0+cpu`; wall `1.3770` s, summed CPU `10.5000` s.

## Method
- Imported via `importlib` without copying: `ITER_TOLS`, `CG_TOLS`, `screen_341`, `dense_eval` from `reports/p8-l04-gap-safe-screening/probe.py`, and `cg_solve_gap`, `pairwise_from_box` from `reports/p8-l04-pairwise-screening/probe.py`.
- For each `(tol, cg_tol)` in `ITER_TOLS × CG_TOLS` (`15` rows): compute `w_t = sensor_placement(K, k=10, sigma=1.0, tol=tol)['weights']`, dense exact gap `Ψ* - Ψ(w_t)`, certified `Ḡ` via `cg_solve_gap` (cross-checked against `sensor_gap_bound`: max abs diff `0.00e+00`), and screening sets `(Z, O)` for §341, §346 (A) (exact Gram), and §346 (B) (interval Gram from CG iterate).

## Results

| `tol` | `cg_tol` | `Ḡ` | `Ψ* − Ψ(w_t)` | CG iters | §341 `(Z, O)` | §341 `Z∩Z*/|Z*|` | (A) `(Z, O)` | (A) `Z∩Z*/|Z*|` | (B) `(Z, O)` | (B) `Z∩Z*/|Z*|` | `(B) − §341` | CG wall (s) | (A) wall (s) | (B) wall (s) |
|---:|---:|---:|---:|---:|:---:|---:|:---:|---:|:---:|---:|---:|---:|---:|---:|
| `1e-01` | `1e-04` | `9.909e-02` | `8.051e-05` | 20 | `(149, 0)` | `67.7%` | `(178, 0)` | `80.9%` | `(178, 0)` | `80.9%` | `+29` | `0.0126` | `0.0026` | `0.0032` |
| `1e-01` | `1e-06` | `9.909e-02` | `8.051e-05` | 28 | `(149, 0)` | `67.7%` | `(178, 0)` | `80.9%` | `(178, 0)` | `80.9%` | `+29` | `0.0152` | `0.0021` | `0.0030` |
| `1e-01` | `1e-08` | `9.909e-02` | `8.051e-05` | 34 | `(149, 0)` | `67.7%` | `(178, 0)` | `80.9%` | `(178, 0)` | `80.9%` | `+29` | `0.0216` | `0.0021` | `0.0048` |
| `1e-02` | `1e-04` | `9.943e-03` | `9.298e-07` | 20 | `(192, 0)` | `87.3%` | `(197, 0)` | `89.5%` | `(197, 0)` | `89.5%` | `+5` | `0.0109` | `0.0019` | `0.0047` |
| `1e-02` | `1e-06` | `9.941e-03` | `9.298e-07` | 28 | `(192, 0)` | `87.3%` | `(197, 0)` | `89.5%` | `(197, 0)` | `89.5%` | `+5` | `0.0214` | `0.0017` | `0.0027` |
| `1e-02` | `1e-08` | `9.941e-03` | `9.298e-07` | 34 | `(192, 0)` | `87.3%` | `(197, 0)` | `89.5%` | `(197, 0)` | `89.5%` | `+5` | `0.0158` | `0.0020` | `0.0028` |
| `1e-03` | `1e-04` | `9.879e-04` | `1.286e-08` | 20 | `(211, 0)` | `95.9%` | `(216, 0)` | `98.2%` | `(216, 0)` | `98.2%` | `+5` | `0.0093` | `0.0017` | `0.0027` |
| `1e-03` | `1e-06` | `9.860e-04` | `1.286e-08` | 28 | `(211, 0)` | `95.9%` | `(216, 0)` | `98.2%` | `(216, 0)` | `98.2%` | `+5` | `0.0174` | `0.0024` | `0.0036` |
| `1e-03` | `1e-08` | `9.860e-04` | `1.286e-08` | 34 | `(211, 0)` | `95.9%` | `(216, 0)` | `98.2%` | `(216, 0)` | `98.2%` | `+5` | `0.0208` | `0.0020` | `0.0031` |
| `1e-04` | `1e-04` | `1.001e-04` | `2.003e-10` | 20 | `(218, 0)` | `99.1%` | `(218, 0)` | `99.1%` | `(218, 0)` | `99.1%` | `+0` | `0.0113` | `0.0019` | `0.0033` |
| `1e-04` | `1e-06` | `9.809e-05` | `2.003e-10` | 28 | `(218, 0)` | `99.1%` | `(218, 0)` | `99.1%` | `(218, 0)` | `99.1%` | `+0` | `0.0144` | `0.0017` | `0.0026` |
| `1e-04` | `1e-08` | `9.809e-05` | `2.003e-10` | 34 | `(218, 0)` | `99.1%` | `(218, 0)` | `99.1%` | `(218, 0)` | `99.1%` | `+0` | `0.0182` | `0.0019` | `0.0028` |
| `1e-06` | `1e-04` | `3.388e-06` | `0.000e+00` | 20 | `(219, 0)` | `99.5%` | `(220, 0)` | `100.0%` | `(220, 0)` | `100.0%` | `+1` | `0.0091` | `0.0016` | `0.0024` |
| `1e-06` | `1e-06` | `9.742e-07` | `0.000e+00` | 28 | `(220, 0)` | `100.0%` | `(220, 0)` | `100.0%` | `(220, 0)` | `100.0%` | `+0` | `0.0128` | `0.0017` | `0.0028` |
| `1e-06` | `1e-08` | `9.741e-07` | `0.000e+00` | 34 | `(220, 0)` | `100.0%` | `(220, 0)` | `100.0%` | `(220, 0)` | `100.0%` | `+0` | `0.0189` | `0.0017` | `0.0026` |

## Oracles
- **O1 (safety):** **PASS** — 0 wrong fixes against `w*` across all 15 rows and all 3 rules (`O1_fail = None`).
- **O2 (dominance):** **PASS** — `(A) ⊇ §341` and `(A) ⊇ (B)` at every row (`O2_fail = None`).
- **Library cross-check:** `max |Ḡ_probe − Ḡ_sensor_gap_bound| = 0.00e+00`.

## Epistemic Status
- **PROVED:** §341 (per-column multiplicative gap-safe screening) and §346 (pairwise gap-safe screening with exact and interval Gram bounds) are valid certificates in exact arithmetic.
- **OBSERVED:** On S4 (`|Z*| = 220`, `|O*| = 0`), §346 (B) matches exact-Gram (A) on all 15/15 rows and certifies from `178/220` (`80.9%`) at `tol = 1e-1` up to `220/220` (`100.0%`) at `tol = 1e-06`, `cg_tol = 1e-04`. Per-column §341 already certifies `149/220` (`67.7%`) at `tol = 1e-1` and `220/220` (`100.0%`) at `tol = 1e-6`, `cg_tol = 1e-8`. The largest pairwise gain `(B) − §341` is `+29` columns at `tol = 1e-01`, `cg_tol = 1e-04` (below the pre-registered 30-column threshold). Pair-test wall time for (B) is `0.0024`–`0.0048` s vs CG wall time `0.0091`–`0.0216` s.
- **CONDITIONAL:** Numerical certification uses IEEE-754 `float64` arithmetic without outward rounding.

## Decision
**SPARSE-GO** + **PER-COLUMN-SUFFICES** — §346 (B) certifies `220/220` (`100.0%` ≥ 50%) of `Z*` with O1–O2 PASS, while `max((B) − §341) = 29 < 30`.

## Next Question Unlocked
Per the pre-registered rule (`SPARSE-GO + PER-COLUMN-SUFFICES`): specify a `src/` screening option `screen="column"` (per-column §341 only) for `sensor_gap_bound` / active-set shrinking.
