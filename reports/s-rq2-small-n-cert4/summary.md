# Gate §326 ∩ §328 ∩ §329 ∩ §330 — Small-N Certified Regret Ratio + Q4′ (#2334)

- **Issue:** #2334 (stacked on #2336, merged `162430ff`)
- **git_sha:** `d8bf0400e754895554372c25f11af704df2fe235`
- **Command:** `reports/s-rq2-small-n-cert4/run.py`
- **Environment:** CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, torch `2.15.0+cpu`, threads `1`
- **Runtime:** wall `608.07 s`, summed CPU `631.06 s` (budget ≤ 30 min)
- **D = 2 cell budget:** `16384` (`700`/`700` D = 2 enclosures hit budget; #2324 used `262144` with `512` hits)
- **§330 tightest final D = 2 cells:** `262174`/`11468800` (`2.29%`)
- **Empty intersections:** `0`
- **Sanity violations (I_lo(n_L) > i_L + 3·se_L):** `[]`
- **Active bounds:** lower `{'L_pi': 404, 'pair_b': 0, 'enclosure': 196}`, upper `{'H': 32, 'F': 397, 'U_ref': 19, 'enclosure': 148, 'global_upper': 4}`

## Pre-registered Predictions

- **P1:** FAIL — D = 2 budget hits = `700` vs `0.5 × 512` = `256.0`.
  - Note: #2324 used a D = 2 cell budget of `2^18` (`262144`) and this run used `2^14` (`16384`) per the 2026-12-25 Architect ruling, so this P1 comparison is conservative against this run.
- **P2:** FAIL — D = 2 median relative width at `n_L` = `3.123652` vs `0.5 × 0.002645` = `0.001322` (ratio `1181.1418×`).
- **P3:** FAIL — `ρ_cert ≤ r̂ + 3·se_r`: `600/600`; `ρ_cert ≥ ρ_2324 − 1e-12`: `388/600`; empty intersections: `0`.
- **P4:** FAIL — Q4′ instance (ii) with §330 first cell count reaching ≤ 1e-2: `53248` (target ≤ 4096).
- **P5:** PASS — §330 (d) contains 16 × 16 Gauss–Legendre reference in `200/200` cubes (`min_slack_frac = 0.07294`).

## Moment Check (8 × 8 GL vs §330 (c) Closed Form & 16 × 16 GL)

- Cells checked (≥ 3 half-diagonals from every crossing): `1000`
- Normalised max diff vs closed form (`max_i |M^quad - M^closed| / max(||M^closed||_∞, ||M^quad||_∞)` and same for `D_k`): `1.043e+00`
- Raw componentwise max rel diff vs closed form (sensitive to cancellation near ~1e-19): `2.681e+00`
- Max rel diff 8 × 8 GL vs 16 × 16 GL: `2.926e-09`

## Enclosure Relative Widths (`statistics.median`)

| Slice | Run | n | min | median | max | ≤ 1e-3 | ≤ 1e-2 |
|---|---|---:|---:|---:|---:|---:|---:|
| D=1 n_L | #2324 | 100 | 1.905e-04 | 4.535e-04 | 9.877e-04 | 100/100 | 100/100 |
| D=1 n_L | #2334 | 100 | 1.898e-04 | 4.538e-04 | 9.977e-04 | 100/100 | 100/100 |
| D=2 n_L | #2324 | 200 | 8.821e-04 | 2.645e-03 | 1.065e-01 | 50/200 | 152/200 |
| D=2 n_L | #2334 | 200 | 1.354e-02 | 3.124e+00 | 1.027e+12 | 0/200 | 0/200 |
| D=1 all | #2324 | 250 | 1.723e-04 | 5.047e-04 | 9.956e-04 | 250/250 | 250/250 |
| D=1 all | #2334 | 250 | 1.881e-04 | 5.125e-04 | 9.977e-04 | 250/250 | 250/250 |
| D=2 all | #2324 | 700 | 8.451e-04 | 2.672e-03 | 1.955e-01 | 189/700 | 558/700 |
| D=2 all | #2334 | 700 | 9.493e-03 | 8.184e-01 | 1.134e+18 | 0/700 | 2/700 |

## Q4′ Instances (D = 2, p = 1e-4, budget 2^16)

Instance (i) 50-digit mpmath reference: `I = 1.5342055181e-04` — contained in §329: `True`, §330: `True`.

| Instance | Rule | I_lo | I_hi | 2^10 | 2^12 | 2^14 | 2^16 | first ≤ 1e-2 | §330 tightest |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| (i) | s329 | 1.475961e-04 | 1.595362e-04 | 4.557e+01 | 5.853e+00 | 5.392e-01 | 8.090e-02 | not reached | 0/65536 |
| (i) | s330 | 1.523520e-04 | 1.544091e-04 | 4.818e+00 | 6.609e-01 | 7.979e-02 | 1.350e-02 | not reached | 31004/65536 |
| (ii) | s329 | 7.586840e-05 | 8.060232e-05 | 8.215e+01 | 2.466e+00 | 3.586e-01 | 6.240e-02 | not reached | 0/65536 |
| (ii) | s330 | 7.784838e-05 | 7.834941e-05 | 4.789e+00 | 2.055e-01 | 3.303e-02 | 6.436e-03 | 53248 | 35564/65536 |

## Worst 5 Cells (by `ρ_cert`)

| family | T | d | p | N | ρ_cert | ρ_2324 | r̂ | ρ_cert/r̂ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 13 | 2 | 2 | 1e-04 | 1 | 0.190529 | 0.652693 | 0.684294 | 0.278432 |
| 23 | 3 | 2 | 1e-04 | 2 | 0.196146 | 0.196146 | 1.000000 | 0.196146 |
| 15 | 3 | 2 | 1e-04 | 1 | 0.219233 | 0.949143 | 0.965155 | 0.227148 |
| 10 | 3 | 1 | 1e-04 | 2 | 0.223071 | 0.675567 | 0.691236 | 0.322714 |
| 31 | 3 | 2 | 1e-04 | 1 | 0.227278 | 0.856237 | 0.869035 | 0.261529 |

## Next change to try

Vectorise §330 (or evaluate it only on cells where it can tighten) so the 600-cell run fits inside the 30 min CPU budget at `D = 2` budget `2^18` (at `2^14` all 700 `D = 2` enclosures hit the cap), and enclose the `D ∈ {4, 8}` cells via gate §331 Gamma reduction on the reduced space (#2341, stacked on this PR).

## LF SHA-256

- `PREDICTIONS.md`: `df1ae903d3ac8b396bf42d1d0d5c9997180c304beadaba891250237c302f9d74`
- `run.py`: `e0f52c9a14c13053d9ec370967c61f48ddb0045d8dc2be801b493aa060fbe33c`
- `results.json`: `4264f2bd384c66c341f47c23f5de218da6bb24fc93d3a629d626e8e6974923b7`
