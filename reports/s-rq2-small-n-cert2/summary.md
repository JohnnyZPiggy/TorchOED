# Small-N Certified Regret Ratio — Gate §326 ∩ §328 (#2317)

- **Issue:** #2317
- **Git SHA at run:** `5346c86f9dc4ea1652ffb332a6b264c4a0baba9a`
- **Command:** `python reports/s-rq2-small-n-cert2/run.py`
- **D = 2 budget:** `262144` cells
- **Environment:** AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD · Python 3.14.6 · torch 2.15.0+cpu · 1 thread
- **Total runtime:** wall `844.15 s`, summed CPU `840.00 s` (budget: ≤ 30 min)
- **Empty intersections (`hi < max(0, lo)`):** `0`
- **Sanity violations (`I_lo(n_L) > i_L + 3·se_L`, D ≤ 2):** `0`
- **Budget hits:** D = 1: `0/250`; D = 2: `512/700` hit the `262144` cell budget.

## Pre-registered Predictions (scored as run)

- **P1:** median relative enclosure width at `n_L` over D = 2 cells ≤ 0.3 → **PASS** (`0.002645`; #2312 true median: `1.385435`).
- **P2:** #2151 worst cell (family 22, T=3, d=1, N=1, p=1e-4) `ρ_cert` ≥ 0.9 → **PASS** (`0.999549`; #2312: `0.864721`).
- **P3:** median `ρ_cert / r̂` at `p = 1e-4` ≥ 0.5 → **PASS** (`0.756748`; #2312 true median: `0.401350`).
- **P4:** `ρ_cert ≤ r̂ + 3·se_r` in 600/600 cells → **PASS** (`600/600`).
- **P5:** `ρ_cert ≥ ρ_2312 − 1e-12` in 600/600 cells → **PASS** (`600/600`).

## Enclosure Relative Width Tables (`n_L`, before #2312 vs after #2317; true `statistics.median`)

| D | Run | Count | Min | Median | Max | ≤ 1e-3 | ≤ 1e-2 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | #2312 (§326) | 100 | `9.542e-04` | `4.831e-01` | `6.785e+00` | 1 | 14 |
| 1 | #2317 (§326 ∩ §328) | 100 | `1.905e-04` | `4.544e-04` | `9.877e-04` | 100 | 100 |
| 2 | #2312 (§326) | 200 | `1.421e-01` | `1.385e+00` | `1.166e+02` | 0 | 0 |
| 2 | #2317 (§326 ∩ §328) | 200 | `8.821e-04` | `2.645e-03` | `1.065e-01` | 50 | 152 |

### All Computed Enclosures (#2317, including non-`n_L` allocations)

| D | Count | Min | Median | Max | ≤ 1e-3 | ≤ 1e-2 | Budget hits |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 250 | `1.723e-04` | `5.047e-04` | `9.956e-04` | 250 | 250 | 0/250 |
| 2 | 700 | `8.451e-04` | `2.672e-03` | `1.955e-01` | 189 | 558 | 512/700 |

## Active Bounds (600 cells)

- **Lower:** `L_pi` = 300, `pair_b` = 0, `enclosure` = 300
- **Upper:** `global_upper` = 3, `H` = 32, `F` = 259, `U_ref` = 10, `enclosure` = 296

## Worst 5 Cells (by `ρ_cert / r̂`)

| Family | T | d | N | D | p | `r̂` | `ρ_2312` | `ρ_cert` | `ρ_cert / r̂` | lo / hi |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 23 | 3 | 2 | 2 | 4 | `1e-04` | `1.000000` | `0.196146` | `0.196146` | `0.196146` | `L_pi` / `F` |
| 23 | 3 | 2 | 2 | 4 | `1e-03` | `1.000000` | `0.236059` | `0.236059` | `0.236059` | `L_pi` / `F` |
| 19 | 3 | 2 | 2 | 4 | `1e-04` | `1.000000` | `0.254895` | `0.254895` | `0.254895` | `L_pi` / `F` |
| 22 | 3 | 1 | 4 | 4 | `1e-04` | `0.992045` | `0.280927` | `0.280927` | `0.283180` | `L_pi` / `F` |
| 23 | 3 | 2 | 4 | 8 | `1e-04` | `1.000000` | `0.284166` | `0.284166` | `0.284166` | `L_pi` / `F` |

## Next Change to Try

- Extend certified cell enclosures beyond D = 2 (all 5 worst remaining cells by `ρ_cert / r̂` have D ≥ 4, where the enclosure is not applied and `L_pi` / `F` are active; `enclosure` is active on the lower bound in 300/300 D ≤ 2 cells), and test §329 prior-independent relative cell enclosures on D = 2 cells that do not meet a density crossing to reduce budget hits.

## LF SHA-256

- `PREDICTIONS.md`: `4ad8fce36407c38f10663dee670525ed468b6ba9179fb93cc5c024b3f6468428`
- `run.py`: `76906f505219547c47f65a8823332fb2b7701b1280ceb021b78f029d5f919a1e`
- `results.json`: `648cbe65ff8516d90e86ef85098c910346f9396d1289bb768bd5e67fd395a760`
