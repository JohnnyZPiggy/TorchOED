# Gate §326 ∩ §328 ∩ §329 — Small-N Certified Regret Ratio + Q4′ (#2324)

- **Issue:** #2324 (stacked on #2323)
- **git_sha:** `067a9748f7a5627db0ef826f43d26a37be29da04`
- **Command:** `reports/s-rq2-small-n-cert3/run.py`
- **Environment:** CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, torch `2.15.0+cpu`, threads `1`
- **Runtime:** wall `914.57 s`, summed CPU `908.38 s` (budget ≤ 30 min)
- **D = 2 cell budget:** `262144` (512/700 D = 2 enclosures hit budget)
- **Empty intersections:** `0`
- **Sanity violations (I_lo(n_L) > i_L + 3·se_L):** `0`
- **Active bounds:** lower `{'L_pi': 300, 'pair_b': 0, 'enclosure': 300}`, upper `{'H': 32, 'F': 259, 'U_ref': 10, 'enclosure': 296, 'global_upper': 3}`

## Pre-registered Predictions

- **P1:** FAIL — D = 2 median relative width at `n_L` = `0.002645` vs `0.5 × 0.002645` = `0.001322` (ratio `1.0000×`).
- **P2:** FAIL — median `ρ_cert / r̂` at `p = 1e-4` = `0.756748` vs `#2323` `0.756748` (Δ = `+0.000000`, target ≥ +0.05).
- **P3:** PASS — §329 (b) applied to `120165539/165417628` (`72.64%`) of final D = 2 cells (target ≥ 50%).
- **P4:** PASS — `ρ_cert ≤ r̂ + 3·se_r`: `600/600`; `ρ_cert ≥ ρ_2323 − 1e-12`: `600/600`.
- **P5:** FAIL — Q4′ instance (ii) with §329 (c) first cell count reaching ≤ 1e-2: `None` (budget 65536).

## Enclosure Relative Widths (`statistics.median`)

| Slice | Run | n | min | median | max | ≤ 1e-3 | ≤ 1e-2 |
|---|---|---:|---:|---:|---:|---:|---:|
| D=1 n_L | #2323 | 100 | 1.905e-04 | 4.544e-04 | 9.877e-04 | 100/100 | 100/100 |
| D=1 n_L | #2324 | 100 | 1.905e-04 | 4.535e-04 | 9.877e-04 | 100/100 | 100/100 |
| D=2 n_L | #2323 | 200 | 8.821e-04 | 2.645e-03 | 1.065e-01 | 50/200 | 152/200 |
| D=2 n_L | #2324 | 200 | 8.821e-04 | 2.645e-03 | 1.065e-01 | 50/200 | 152/200 |
| D=1 all | #2323 | 250 | 1.723e-04 | 5.047e-04 | 9.956e-04 | 250/250 | 250/250 |
| D=1 all | #2324 | 250 | 1.723e-04 | 5.047e-04 | 9.956e-04 | 250/250 | 250/250 |
| D=2 all | #2323 | 700 | 8.451e-04 | 2.672e-03 | 1.955e-01 | 189/700 | 558/700 |
| D=2 all | #2324 | 700 | 8.451e-04 | 2.672e-03 | 1.955e-01 | 189/700 | 558/700 |

## Q4′ Instances (D = 2, p = 1e-4, budget 2^16)

Instance (i) 50-digit mpmath reference: `I = 1.5342055181e-04` — contained in §328: `True`, §329: `True`.

| Instance | Rule | I_lo | I_hi | 2^10 | 2^12 | 2^14 | 2^16 | first ≤ 1e-2 | §329 applied |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| (i) | s328 | 1.462725e-04 | 1.612798e-04 | 4.557e+01 | 5.853e+00 | 5.421e-01 | 1.026e-01 | not reached | 0/65536 |
| (i) | s329 | 1.475961e-04 | 1.595362e-04 | 4.557e+01 | 5.853e+00 | 5.392e-01 | 8.090e-02 | not reached | 65356/65536 |
| (ii) | s328 | 7.514125e-05 | 8.157199e-05 | 8.215e+01 | 2.466e+00 | 3.723e-01 | 8.558e-02 | not reached | 0/65536 |
| (ii) | s329 | 7.586840e-05 | 8.060232e-05 | 8.215e+01 | 2.466e+00 | 3.586e-01 | 6.240e-02 | not reached | 65236/65536 |

## Worst 5 Cells (by `ρ_cert`)

| family | T | d | p | N | ρ_cert | ρ_2323 | r̂ | ρ_cert/r̂ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 23 | 3 | 2 | 1e-04 | 2 | 0.196146 | 0.196146 | 1.000000 | 0.196146 |
| 29 | 2 | 2 | 1e-04 | 2 | 0.228281 | 0.228281 | 0.746017 | 0.305999 |
| 23 | 3 | 2 | 1e-03 | 2 | 0.236059 | 0.236059 | 1.000000 | 0.236059 |
| 19 | 3 | 2 | 1e-04 | 2 | 0.254895 | 0.254895 | 1.000000 | 0.254895 |
| 22 | 3 | 1 | 1e-04 | 4 | 0.280927 | 0.280927 | 0.992045 | 0.283180 |

## Next change to try

Pending [Math] #2328: derive and verify a prior-independent relative cell enclosure on cubes that meet or approach a density crossing `f_k = f_j`, then intersect it with §326 ∩ §328 ∩ §329 to close the remaining gap on crossing-straddling cells.

## LF SHA-256

- `PREDICTIONS.md`: `24d96e77cf136e66a1a2ea5fbf63fd669e1e1194dcaa8fff7c69a8f62af99578`
- `run.py`: `86505ea53fbbcf6b4a63237aa27225c54c70e6d3f9b97e971adddd78b6662617`
- `results.json`: `220950a2a0431e1dba16d4ab2461986acdf37c05eab055e8f5146ee50bef403f`
