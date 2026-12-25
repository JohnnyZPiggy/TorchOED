# Gate §326 Certified Small-N Regret Ratio on 600 Frozen K = 3 Cells (#2304)

- **Code run:** `run.py` as committed in this PR (uncommitted working tree at run time; `results.json` `git_sha` = `225c69a49565886f75180ab266cdb41d2b16aaf1`, the predictions commit), command `python reports/s-rq2-small-n-cert/run.py 262144`.
- **Host / environment:** Windows `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, PyTorch `2.15.0+cpu`, `torch.set_num_threads(1)`.
- **Total script time (`D2_BUDGET = 262144 = 2^18`):** **395.06 s wall** / **392.44 s CPU** (within the 30-min cap).
  - *Budget note:* The initial run at `D2_BUDGET = 2^20` reached `400/600` cells at `1698.7 s` wall time (projected > 30 min), so per Issue #2304 it was stopped and re-run once with `D2_BUDGET = 2^18` (`262144`). The partial `2^20` run was discarded; P1–P4 are scored on the `2^18` run only.
- **Sanity check (`I_lo(n_L) ≤ i_L + 3·se_L` for `D ≤ 2`):** **0 violations** (300/300 cells pass).
- **Numerical note:** When `m_l == 0` in a wide cell, `log(u_k / m_l) = +inf` falls back to the §326 (c) pointwise cap `sum pi_k u_k log(1/pi_k)`; when any `l_k == 0`, the cell lower bound safely falls back to `0.0`. Results are float64 measurements (conditional on float64 arithmetic), not outward-rounded interval arithmetic.

## Pre-registered Predictions (copied from `PREDICTIONS.md`)

- **P1:** median ρ_cert / r̂ at p = 1e-4 ≥ 0.35.
- **P2:** ρ_cert ≤ r̂ + 3·se_r in 600/600 cells.
- **P3:** in the #2151 worst cell (family 22, T = 3, d = 1, N = 1, p = 1e-4), ρ_cert ≥ 0.9.
- **P4:** ρ_cert ≥ `global_ratio` − 1e-12 in 600/600 cells.

## Per-Prior Table (next to #2151 `global_ratio / r̂`)

| `p` | Cells | Median `ρ_cert / r̂` | Min `ρ_cert / r̂` | Median `global_ratio / r̂` | Min `global_ratio / r̂` | Worst cell (`ρ_cert / r̂`) |
|---:|---:|---:|---:|---:|---:|---|
| 1e-4 | 120 | **0.4002** | **0.1961** | 0.3107 | 0.0962 | fam 23, T=3, d=2, N=2 (`0.1961`, `L_pi`/`F`) |
| 1e-3 | 120 | 0.4561 | 0.2361 | 0.3704 | 0.1223 | fam 23, T=3, d=2, N=2 (`0.2361`, `L_pi`/`F`) |
| 1e-2 | 120 | 0.5845 | 0.2968 | 0.4818 | 0.1730 | fam 23, T=3, d=2, N=2 (`0.2968`, `L_pi`/`F`) |
| 0.1 | 120 | 0.7628 | 0.4018 | 0.6324 | 0.2666 | fam 23, T=3, d=2, N=2 (`0.4018`, `L_pi`/`F`) |
| 1/3 | 120 | 0.8068 | 0.5245 | 0.7441 | 0.3642 | fam 23, T=3, d=2, N=2 (`0.5245`, `L_pi`/`F`) |

- **#2151 worst cell (`family=22, T=3, d=1, N=1, p=1e-4`):** `global_ratio = 0.096225` → **`ρ_cert = 0.864721`** (`r_hat = 1.0`, `lo_src = enclosure`, `hi_src = enclosure`).

## Active Bounds (600 cells)

- **Lower bound (`Ĩ_lo(n_L)`):** `L_pi` 462, `enclosure` 138, `pair_b` 0.
- **Upper bound (`min{global_upper, max_n Ĩ_hi(n)}`):** `F` 366, `enclosure` 179, `H` 32, `U_ref` 20, `global_upper` 3.

## Achieved Enclosure Relative Widths `(I_hi − I_lo) / I_lo`

| `D` | Cells (`n_L`) | Cell budget | Min | Median | Max | `≤ 1e-3` | `≤ 1e-2` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 100 | 65,536 (`2^16`) | 0.00095 | 0.48306 | 6.78485 | 1/100 | 14/100 |
| 2 | 200 | 262,144 (`2^18`) | 0.14215 | 1.38543 | 116.58583 | 0/200 | 0/200 |

Note: `enc_widths` in `results.json` lists only the 300 enclosures at `n_L` (950 were computed).

## Prediction Results

- **P1:** **HIT** — median `ρ_cert / r̂` at `p = 1e-4` is **`0.4002 ≥ 0.35`** (vs `0.3107` in #2151).
- **P2:** **HIT** — `ρ_cert ≤ r̂ + 3·se_r` in **600/600** cells.
- **P3:** **MISS** — in family 22 (`T=3, d=1, N=1, p=1e-4`), `ρ_cert = 0.864721 < 0.9` (up from `0.096225`).
- **P4:** **HIT** — `ρ_cert ≥ global_ratio − 1e-12` in **600/600** cells.

## Next change to try

Wait for `[Math] #2308` (second-order D = 2 cell enclosure): the first-order §326 (c) enclosure lifts `p = 1e-4` median `ρ_cert / r̂` from `0.3107` to `0.4002` and lifts the worst `D = 1` cell from `0.0962` to `0.8647`, but `D = 2` cells remain wide at `2^18` cells (median relative width `1.38543`, `0/200` reaching `≤ 1e-2`), leaving `family=23, T=3, d=2, N=2` at `0.1961` (`L_pi`/`F`).

## Report File LF SHA-256

- `reports/s-rq2-small-n-cert/PREDICTIONS.md`: `36ed9a27cc749ba944d8a75ba1b8621b9ce57c0b03d75196336ded2a70d349b1`
- `reports/s-rq2-small-n-cert/run.py`: `abf22862a8e07c5c3e8d2aef3d4967a574aaa011a74d07ba9981b71bd86bf300`
- `reports/s-rq2-small-n-cert/results.json`: `324bbd3aed81e3ab5c478b01525d83ddd1be63d3134508037ed77fb1c3c9da8e`
- `reports/s-rq2-small-n-cert/summary.md`: `<self>`
