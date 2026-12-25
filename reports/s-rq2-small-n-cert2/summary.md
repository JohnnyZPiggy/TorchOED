# Small-N Certified Regret Ratio — Gate §326 ∩ §328 (#2317)

- **Issue:** #2317
- **Git SHA at run:** `5f6dc6e3b3f4eb3a3e83c35fcfb80e8fd8282793`
- **Command:** `python reports/s-rq2-small-n-cert2/run.py`
- **D = 2 budget:** `262144` cells
- **Environment:** AMD Ryzen 7 4800H with Radeon Graphics · Python 3.14.6 · torch 2.15.0+cpu · 1 thread
- **Total runtime:** wall `852.16 s`, summed CPU `845.77 s` (budget: ≤ 30 min)
- **Sanity violations (`I_lo(n_L) > i_L + 3·se_L`, D ≤ 2):** `0`

## Pre-registered Predictions (scored as run)

- **P1:** median relative enclosure width at `n_L` over D = 2 cells ≤ 0.3 → **PASS** (`0.002616`; #2312: `1.385`).
- **P2:** #2151 worst cell (family 22, T=3, d=1, N=1, p=1e-4) `ρ_cert` ≥ 0.9 → **PASS** (`0.999549`; #2312: `0.864721`).
- **P3:** median `ρ_cert / r̂` at `p = 1e-4` ≥ 0.5 → **PASS** (`0.734520`; #2312: `0.4002`).
- **P4:** `ρ_cert ≤ r̂ + 3·se_r` in 600/600 cells → **PASS** (`600/600`).
- **P5:** `ρ_cert ≥ ρ_2312 − 1e-12` in 600/600 cells → **PASS** (`600/600`).

## Enclosure Relative Width Tables (`n_L`, before #2312 vs after #2317)

| D | Run | Count | Min | Median | Max | ≤ 1e-3 | ≤ 1e-2 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | #2312 (§326) | 100 | `9.542e-04` | `4.828e-01` | `6.785e+00` | 1 | 14 |
| 1 | #2317 (§326 ∩ §328) | 100 | `1.905e-04` | `4.517e-04` | `9.877e-04` | 100 | 100 |
| 2 | #2312 (§326) | 200 | `1.421e-01` | `1.372e+00` | `1.166e+02` | 0 | 0 |
| 2 | #2317 (§326 ∩ §328) | 200 | `8.821e-04` | `2.616e-03` | `1.065e-01` | 50 | 152 |

### All Computed Enclosures (#2317, including non-`n_L` allocations)

| D | Count | Min | Median | Max | ≤ 1e-3 | ≤ 1e-2 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 250 | `1.723e-04` | `5.007e-04` | `9.956e-04` | 250 | 250 |
| 2 | 700 | `8.451e-04` | `2.671e-03` | `1.955e-01` | 189 | 558 |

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

- Extend certified cell enclosures or importance-sampled/sub-cube bounds beyond D = 2 (all 5 worst remaining cells by `ρ_cert / r̂` have D ≥ 4, where the enclosure is not applied and `L_pi` / `F` are active; `enclosure` is active on the lower bound in 300/300 D ≤ 2 cells).

## LF SHA-256

- `PREDICTIONS.md`: `4ad8fce36407c38f10663dee670525ed468b6ba9179fb93cc5c024b3f6468428`
- `run.py`: `e4de0d56d04620ffe0d6fa2adabf5e1eb6939f1a3db9db4d5f868a39fde0efd1`
- `results.json`: `c9ae3054ddc12b105ab4f8401110d2685aee4e5e90dfc663c0a0e9c6a97bb16d`
