# P15 / L10 — §354 Exact Integer Coverage Decision vs Float64 Staircase (#2605)

- **Decision:** **EXACT-GO**
- **Secondary label:** **FLOAT-MISMATCH**
- **Measured `probe.py` git SHA:** `a21f1cc836ca43eaf401c955ff4324f844d1e10f`
- **Host:** `Windows-11-10.0.26300-SP0`, CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, torch `2.15.0+cpu`, mpmath `1.3.0`
- **Runtime:** wall `14.4361 s`, summed CPU `83.8594 s`
- **Seeds:** F2 `7100..7149`, F4 `7200..7249`, rounding scale `L = 100`

## Question

On the 77 open F2/F4 fronts with candidate rows rounded to `q = 2` decimal digits (`L = 100`):
1. Does the exact §354(c) staircase (in its A1 exact rational / certified-interval form) decide `C(R) <= delta` with zero mismatches against exact brute force using `K + 1` strict queries?
2. Does the plain float64 implementation of the same staircase ever disagree with the exact decision — i.e., is §354(d)'s "not certified" warning a real failure mode on these instances or only an a-priori risk?

## Rounded-Instance Caveat

Candidate rows are `v_i = round(100 * f_i) in Z^3` (Python `round`, ties to even; `L = 100`). This defines a **new rounded instance family**. Per §354(d), rounding changes the instance and certifies nothing about the unrounded float64 fronts of earlier probes (unrounded transfer is tracked separately in [Math] #2606).

## Math (§354 + Amendment A1)

- **Integer separation (§354(a)):** For `S = sum_i c_i v_i v_i^T`, `D = det(S) in Z_{>=1}`, `H = tr(adj S) in Z_{>=1}`, `B = n F_int^2`, `N = B^p`, `J = p B^{p-1}` (`p = 3`), distinct normalised coordinates `x = (1/p) log det M`, `y = -log tr M^{-1}` are separated by at least `g_1 = log(1 + 1/N)/p` and `g_2 = log(1 + 1/(J N))`.
- **Exact rational reformulation (A1):** Put `A = D` (exact `int`) and `B = (D/H)^p` (exact `Fraction`). Then `T_C = max_z min_{r in R} max(1, A_z/A_r, B_z/B_r)` is an exact `Fraction` with `C(R) = log(T_C)/p`. For a shift factor `T = exp(p delta)`, `x_z > r_x + delta <=> A_z > T A_r` and `y_z <= r_y + delta <=> B_z <= T B_r`.
- **Exact / certified comparisons (A1):**
  - `delta = 0` (`T = 1`) and `delta = C(R)` (`T = T_C`): exact `Fraction` arithmetic, zero `log`/`exp`.
  - `delta = 0.01 * L_x` (`T = T_Lx^{1/100}`): exact integer power test `Q^100` vs `T_Lx`.
  - `delta = C(R) * (1 -/+ 1e-6)` (`T = T_C^{a/b}`, `b = 10^6`): certified interval arithmetic via `mpmath.iv` at `dps = 100` (escalating to `200` if needed) on `b * log(Q) - a * log(T_C)`. Any interval containing `0` is recorded as `UNKNOWN` (never decided by rounding or tolerance).

## Method

- **Instances:** All 77 `(family, idx, n)` keys from `reports/p15-l10-certified-sandwich/results.json` (`F2`: `n in {4, 6}`, `seed = 7100 + idx`; `F4`: `n in {5, 7}`, `seed = 7200 + idx`).
- **Enumeration & representatives:** Compositions imported from `reports/p15-l10-local-exchange/probe.py`; `extreme_envelope` imported from `reports/p15-l10-sandwich-weights/probe.py` on the float64 objective tensor of nonsingular designs (`D > 0`), mapped back by index. Across all 77 instances, dominated envelope points in exact coordinates = `0`.
- **Tested pairs:** `274` `(instance, delta)` pairs across `delta in {0, C(R), C(R)(1-1e-6), C(R)(1+1e-6), 0.01*L_x}` (skipping duplicates; `40/77` instances have `C(R) > 0`).

## Results by Family / `n` and Combined

### Cost and Query Counts

| Group | Instances | Median `|Z_n|` | Median `K + 1` | Median `Q_cert(1e-4)` (#2564) | Median total (`Q_cert + K + 1`) |
|---|---:|---:|---:|---:|---:|
| `F2_n4` | 12 | 75 | 3 | 3 | 6 |
| `F2_n6` | 23 | 381 | 4 | 5 | 9 |
| `F4_n5` | 21 | 186 | 3 | 3 | 6 |
| `F4_n7` | 21 | 696 | 4 | 5 | 9 |
| **Combined** | **77** | **381** | **4** | **4** | **7** |

### Observed Separation vs §354(a) Bounds and Float64 Error

| Group | Min obs `gap_x` | Min §354(a) `g_1` | Max `|err_x|` | Min obs `gap_y` | Min §354(a) `g_2` | Max `|err_y|` |
|---|---:|---:|---:|---:|---:|---:|
| `F2_n4` | 3.243e-05 | 8.756e-18 | 4.601e-11 | 1.404e-06 | 7.737e-29 | 1.380e-10 |
| `F2_n6` | 3.150e-07 | 1.411e-18 | 1.276e-10 | 1.938e-06 | 3.690e-30 | 3.829e-10 |
| `F4_n5` | 4.060e-06 | 7.877e-18 | 9.799e-10 | 1.008e-05 | 6.486e-29 | 2.940e-09 |
| `F4_n7` | 4.586e-08 | 1.307e-18 | 1.173e-09 | 1.633e-07 | 3.249e-30 | 3.518e-09 |
| **Combined** | **4.586e-08** | **1.307e-18** | **1.173e-09** | **1.633e-07** | **3.249e-30** | **3.518e-09** |

### Exact vs Brute-Force and Float64 Decisions by `delta`

| `delta` label | Pairs | `E vs B` mismatches | `UNKNOWN` | Exact equalities | `Fl vs E` mismatches |
|---|---:|---:|---:|---:|---:|
| `0` | 77 | 0 | 0 | 522 | 11 |
| `C` | 40 | 0 | 0 | 47 | 15 |
| `C_minus` | 40 | 0 | 0 | 0 | 0 |
| `C_plus` | 40 | 0 | 0 | 0 | 0 |
| `0.01_Lx` | 77 | 0 | 0 | 0 | 0 |
| **Total** | **274** | **0** | **0** | **569** | **26** |

Although `max(|err_x|, |err_y|) < min_gap / 2` holds on `77/77` instances for **unshifted** coordinates, float64 still produces **`26` mismatches across `274` pairs** (`11` at `delta = 0`, `15` at `delta = C(R)`). Every mismatch occurs at an exact boundary equality (`exact_margin == 0` in exact arithmetic) where float64 rounding flips a strict comparison (`E = True`, `Fl = False`).

### All Float64 vs Exact Mismatches (`Fl vs E`)

| Family | `idx` | `n` | `delta` label | `delta` | `E` | `Fl` | Design `z` | Exact margin | Float margin |
|---|---:|---:|---|---:|---|---|---:|---:|---:|
| F2 | 0 | 6 | `C` | 2.306010e-02 | True | False | 36 | -8.289e-61 | 2.082e-17 |
| F2 | 11 | 6 | `C` | 7.089782e-03 | True | False | 347 | -8.295e-61 | 1.084e-16 |
| F2 | 15 | 4 | `C` | 1.216521e-02 | True | False | 46 | 4.145e-61 | 1.336e-16 |
| F2 | 16 | 4 | `C` | 3.830664e-03 | True | False | 55 | -8.298e-61 | 2.238e-16 |
| F2 | 18 | 4 | `0` | 0.000000e+00 | True | False | 33 | 0.000e+00 | 1.665e-16 |
| F2 | 31 | 6 | `0` | 0.000000e+00 | True | False | 369 | 0.000e+00 | 1.110e-16 |
| F2 | 35 | 6 | `0` | 0.000000e+00 | True | False | 42 | 0.000e+00 | 2.220e-16 |
| F2 | 47 | 6 | `C` | 8.141935e-04 | True | False | 165 | 1.659e-60 | 2.709e-16 |
| F2 | 49 | 6 | `0` | 0.000000e+00 | True | False | 112 | 0.000e+00 | 1.110e-16 |
| F4 | 0 | 5 | `C` | 1.974188e-03 | True | False | 74 | 5.808e-60 | 5.751e-16 |
| F4 | 3 | 7 | `C` | 1.177496e-02 | True | False | 52 | 4.148e-60 | 1.509e-16 |
| F4 | 9 | 7 | `0` | 0.000000e+00 | True | False | 202 | 0.000e+00 | 1.457e-16 |
| F4 | 13 | 5 | `C` | 2.722537e-02 | True | False | 114 | 8.289e-61 | 1.804e-16 |
| F4 | 14 | 7 | `0` | 0.000000e+00 | True | False | 52 | 0.000e+00 | 1.665e-16 |
| F4 | 16 | 5 | `0` | 0.000000e+00 | True | False | 29 | 0.000e+00 | 2.776e-17 |
| F4 | 16 | 7 | `C` | 1.505390e-02 | True | False | 179 | 0.000e+00 | 1.839e-16 |
| F4 | 19 | 5 | `0` | 0.000000e+00 | True | False | 164 | 0.000e+00 | 5.551e-17 |
| F4 | 20 | 7 | `C` | 6.693451e-03 | True | False | 561 | 1.245e-60 | 1.735e-16 |
| F4 | 23 | 5 | `C` | 1.541565e-02 | True | False | 140 | 1.659e-60 | 5.829e-16 |
| F4 | 29 | 7 | `C` | 1.328576e-02 | True | False | 293 | 0.000e+00 | 7.286e-17 |
| F4 | 31 | 7 | `0` | 0.000000e+00 | True | False | 485 | 0.000e+00 | 2.220e-16 |
| F4 | 33 | 7 | `C` | 2.837201e-02 | True | False | 284 | -3.318e-60 | 7.355e-16 |
| F4 | 39 | 5 | `C` | 1.342724e-02 | True | False | 100 | -4.145e-61 | 5.378e-17 |
| F4 | 48 | 5 | `0` | 0.000000e+00 | True | False | 159 | 0.000e+00 | 1.388e-17 |
| F4 | 48 | 7 | `0` | 0.000000e+00 | True | False | 513 | 0.000e+00 | 4.163e-17 |
| F4 | 49 | 7 | `C` | 2.397933e-02 | True | False | 424 | -4.157e-61 | 5.204e-17 |

## Oracles (O1–O4)

- **O1 (§354(e) witness):** **PASS** — raw coverage `2`, normalised `0.405465108108164` (abs error vs `log(3/2)`: `0.000e+00` <= `1e-15`).
- **O2 (Architect ruling, first 5 instances):** **PASS**
  - **(i) 60-digit `mpmath` oracle:** **PASS** — max relative error of exact `(D, H)` vs 60-digit `mpmath.det(M)` and `tr(M^-1)` = `1.739e-55` (<= `1e-50`).
  - **(ii) Float64 condition-scaled diagnostic:** **PASS** — max float64 relative error = `3.829e-10`, max `cond_2(M)` = `8.499e+07`, max `rel_err / cond_2(M)` = `2.349e-16` (<= `1e-14`).
- **O3 (boundary consistency):** **PASS** — rational `(E)` returns `YES` at `T = T_C` on all 77 instances and certified `NO` (0 `UNKNOWN`) at `delta = C(R)(1 - 1e-6)` on all `40` instances with `T_C > 1`.
- **O4 (A1 one-design 60-digit witness, `p = n = 3, L = 100`):** **PASS** — naive 60-digit threshold residual `thr60 - 1 = -1.322e-60` makes `1 > thr60` wrongly `True`; rational staircase returns `YES` (`True`) with `2` exact equalities and `0` `UNKNOWN`.

## PROVED vs OBSERVED

- **PROVED:** §354(a)–(c) integer separation, exact strict oracle, and `K + 1`-query staircase equivalence; A1 exact rational reformulation `C(R) = log(T_C)/p` and exact `Fraction` / integer-power comparisons.
- **OBSERVED:** All `mpmath` 60-digit / `mpmath.iv` interval evaluations, the `274`-pair empirical counts (`0` `E vs B` mismatches, `0` `UNKNOWN`, `569` exact equalities, `26` `Fl vs E` mismatches), observed gaps, and float64 errors on the 77 rounded instances. Note also (per A1) that `FLOAT-OBSERVED-SAFE` is strictly an empirical label because unshifted coordinate gaps do not certify comparisons against arbitrary shifted thresholds — as demonstrated here, where `77/77` instances pass the unshifted half-gap check yet `26` shifted-threshold comparisons fail in float64.

## Decision

- **Primary:** **EXACT-GO** (`E vs B` mismatches = `0`, `UNKNOWN` = `0`, O1–O4 all PASS). The exact §354(c) / A1 staircase decides `C(R) <= delta` with median `4` strict queries (vs median `381` nonsingular designs; median total with #2564 certified sandwich = `7`).
- **Secondary:** **FLOAT-MISMATCH** (`26` `Fl vs E` mismatches out of `274` pairs). Plain float64 staircases are unsafe in practice at exact coverage boundaries on these rounded fronts; any library certificate must use the exact integer/rational test.

## Next Question Unlocked

With `EXACT-GO` and `FLOAT-MISMATCH`, the exact certificate costs only median `K + 1 = 4` strict queries, and float64 cannot be trusted at the boundary. The two open pieces are: (1) a non-enumerative exact strict integer oracle (integer branch-and-bound using the §354(b) / A1 exact integer test), and (2) transferring exact coverage certificates from rounded integer rows back to unrounded real rows ([Math] #2606).
