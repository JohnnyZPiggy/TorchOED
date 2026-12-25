# Gate §331 — Gamma-Reduced Enclosures for D ∈ {4, 8} (#2341)

- **Issue:** #2341 (stacked on PR #2350 / #2334)
- **git_sha:** `771837c4c647b9b0d78dc5498cf2dd4e14a8b4aa`
- **Base results (D ≤ 2 copied):** `reports/s-rq2-small-n-cert4/results.json`
- **Command:** `reports/s-rq2-small-n-cert5/run.py 65536`
- **Environment:** CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, torch `2.15.0+cpu`, threads `1`
- **Runtime:** wall `507.43 s`, summed CPU `504.98 s` (budget ≤ 30 min)
- **Box budget:** `65536` (`137/269` D ≥ 4, R ≤ 3 `n_L` enclosures hit budget)
- **Empty intersections:** `0`
- **Sanity (i) — 20 D ≤ 2 seed-0 intersections failed:** `0/20`
- **Sanity (ii) — I_lo(n_L) > i_L + 3·se_L violations:** `0`
- **Active bounds (D ≥ 4):** lower `{'L_pi': 31, 'pair_b': 0, 'enclosure': 269}`, upper `{'H': 27, 'F': 172, 'U_ref': 0, 'enclosure': 101, 'global_upper': 0}`

## Pre-registered Predictions

- **P1:** FAIL — R ≤ 3 for `1500/2450` (`61.22%`) of unique D ∈ {4, 8} (cell, allocation) pairs (target ≥ 90%).
- **P2:** PASS — median relative enclosure width at `n_L` (D ≥ 4, R ≤ 3) = `1.102089e-03` (target ≤ 1e-2).
- **P3:** PASS — median `ρ_cert / r̂` over the 300 D ≥ 4 cells: `0.679078` (#2336) → `0.976756` (Δ = `+0.297678`, target ≥ +0.10).
- **P4:** PASS — `ρ_cert ≤ r̂ + 3·se_r`: `300/300`; `ρ_cert ≥ ρ_2336 − 1e-12`: `300/300`.
- **P5:** FAIL — min `ρ_cert / r̂` over all 600 cells = `0.227148` (target ≥ 0.40).

## R Histogram (unique D ∈ {4, 8} (cell, allocation) pairs)

| R | count | share |
|---:|---:|---:|
| 1 | 250 | 10.20% |
| 2 | 1100 | 44.90% |
| 3 | 150 | 6.12% |
| 4 | 800 | 32.65% |
| 6 | 150 | 6.12% |

## Relative Enclosure Widths at `n_L` (D ≥ 4, R ≤ 3)

| Slice | n | min | median | max | ≤ 1e-3 | ≤ 1e-2 |
|---|---:|---:|---:|---:|---:|---:|
| All R ≤ 3 | 269 | 3.793e-04 | 1.102e-03 | 2.648e-02 | 132/269 | 250/269 |
| D = 4 | 191 | 5.438e-04 | 1.885e-03 | 2.648e-02 | 86/191 | 173/191 |
| D = 8 | 78 | 3.793e-04 | 9.487e-04 | 1.178e-02 | 46/78 | 77/78 |
| R = 1 | 81 | 5.438e-04 | 7.711e-04 | 9.921e-04 | 81/81 | 81/81 |
| R = 2 | 188 | 3.793e-04 | 2.606e-03 | 2.648e-02 | 51/188 | 169/188 |

## `ρ_cert / r̂` for D ≥ 4 Before (#2336) and After (§331)

| Slice | n | min before | med before | min after | med after | Δ med |
|---|---:|---:|---:|---:|---:|---:|
| D ∈ {4, 8} | 300 | 0.1961 | 0.6791 | 0.5465 | 0.9768 | +0.2977 |
| D = 4 | 200 | 0.1961 | 0.6027 | 0.5465 | 0.9797 | +0.3770 |
| D = 8 | 100 | 0.2842 | 0.8346 | 0.6269 | 0.9762 | +0.1415 |

## Worst 5 Cells over All 600 (by `ρ_cert / r̂`)

| family | T | d | p | N | D | ρ_cert | ρ_2336 | r̂ | ρ_cert/r̂ | lo_src | hi_src |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 15 | 3 | 2 | 0.0001 | 1 | 2 | 0.219233 | 0.949143 | 0.965155 | 0.227148 | L_pi | F |
| 19 | 3 | 2 | 0.0001 | 1 | 2 | 0.227408 | 0.986941 | 1.000000 | 0.227408 | enclosure | F |
| 33 | 2 | 2 | 0.0001 | 1 | 2 | 0.227625 | 0.971176 | 1.000000 | 0.227625 | L_pi | F |
| 19 | 3 | 2 | 0.001 | 1 | 2 | 0.230696 | 0.993035 | 1.000000 | 0.230696 | enclosure | F |
| 20 | 2 | 1 | 0.0001 | 2 | 2 | 0.245598 | 0.981272 | 1.000000 | 0.245598 | L_pi | F |

## Next change to try

Evaluate R ≥ 4 cases and any budget-hit R = 3 boxes with tighter reduced-space enclosures (or a relative-rate bound on the reduced Gamma space), and re-run D = 2 at budget 2^18 once §330 is vectorised so the 600-cell minimum reflects full-budget enclosures.

## LF SHA-256

- `PREDICTIONS.md`: `38671f72dcc2db18584ccdc0aeeef208ff86d0792a7fdb0dc0b992d934281731`
- `run.py`: `d15cc3f5dd44f25a16243010fd90a326407642542d99ed955ce58b09cce51c9f`
- `results.json`: `001ba5660123a722d65f1c040c3bb3980f783614e0ff00110810637a1bfcdcc4`
