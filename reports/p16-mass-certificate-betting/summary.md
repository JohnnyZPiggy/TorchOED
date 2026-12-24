# P16 W95 / S RQ2 — §318 (`bernstein`) vs §320 (`betting`) Certificate Report (#2243)

- **Environment:** AMD Ryzen 7 4800H with Radeon Graphics, `Windows-11-10.0.26300-SP0`, Python `3.14.6`, torch `2.15.0+cpu`, 6 CPU worker processes (`torch.set_num_threads(1)` per worker).
- **Library SHA:** `d3426cd433de32e01eb7149482f605ee922ca065` (stacked on PR #2246 / `feat/2237-betting-cs-320`).
- **Command:** `.venv\Scripts\python.exe reports/p16-mass-certificate-betting/run.py --workers 6`
- **Wall time:** `991.047 s` (16 min 31 s, within the 30-min CPU cap).
- **Protocol:** `step=5`, default starts, `alpha=0.05`, `crn_seed = 7_000_000 + seed`, same seeds and `k` as #2227 (`P16-C1`: `k=20`, `P16-C2`: `k=5`, `P16-C3`: `k=5`, `P16-C5`: `k=5`). Because the library SHA differs from #2227 (`dfd9cff6`), both `cs="bernstein"` and `cs="betting"` were run fresh on the same host and SHA.

## Run 1 — Fixed `D = 400` `regret_bound`

| Case | k | Envelope size | `bernstein` median (max) | `betting` median (max) | Ratio (`betting` / `bernstein`) |
|---|---:|---:|---:|---:|---:|
| P16-C1 | 20 | 31 | 0.141404 (0.160199) | 0.069204 (0.087118) | 0.489× |
| P16-C2 | 5 | 31 | 0.141343 (0.144946) | 0.070098 (0.072740) | 0.496× |
| P16-C3 | 5 | 73 | 0.172583 (0.186817) | 0.085644 (0.103235) | 0.496× |
| P16-C5 | 5 | 31 | 0.135623 (0.141553) | 0.067155 (0.069936) | 0.495× |

## Run 2 — Doubling Rule (`cap = 400 · 2^6 = 25600`)

| Case | ε | `cs` | Certified | Median `draws_used` (max) | Median `regret_bound` (max) | Total CPU s |
|---|---:|---|---:|---:|---:|---:|
| P16-C1 | 0.05 | `bernstein` | 20/20 (100%) | 1600 (3200) | 0.044215 (0.049808) | 130.210 |
| P16-C1 | 0.05 | `betting` | 20/20 (100%) | 800 (800) | 0.038292 (0.043936) | 45.209 |
| P16-C1 | 0.02 | `bernstein` | 20/20 (100%) | 6400 (6400) | 0.014577 (0.019874) | 399.505 |
| P16-C1 | 0.02 | `betting` | 20/20 (100%) | 1600 (3200) | 0.014971 (0.019874) | 149.187 |
| P16-C2 | 0.05, 0.02 | both | `NOT_RUN` | — | — | — |
| P16-C3 | 0.05, 0.02 | both | `NOT_RUN` | — | — | — |
| P16-C5 | 0.05 | `bernstein` | 5/5 (100%) | 1600 (3200) | 0.042817 (0.045860) | 502.540 |
| P16-C5 | 0.05 | `betting` | 5/5 (100%) | 800 (800) | 0.033507 (0.039874) | 149.016 |
| P16-C5 | 0.02 | `bernstein` | 5/5 (100%) | 6400 (6400) | 0.012299 (0.016704) | 1787.373 |
| P16-C5 | 0.02 | `betting` | 5/5 (100%) | 1600 (3200) | 0.016496 (0.019420) | 376.906 |

*Note:* `P16-C2` and `P16-C3` Run 2 were marked `NOT_RUN`, matching #2227's CPU time-cap scoping. All `bernstein` medians reproduce #2227 (`dfd9cff6`) identically.

## Pre-registered predictions

- **B1** (median `D = 400` `regret_bound` with `betting` ≤ 0.7 × `bernstein` in ≥ 3 of 4 cases): **HIT** (4/4 cases: 0.489×, 0.496×, 0.496×, 0.495×).
- **B2** (at `ε = 0.05`, `betting` certifies at least as many seeds as `bernstein` in every tested case): **HIT** (`P16-C1`: 20/20 vs 20/20; `P16-C5`: 5/5 vs 5/5; `P16-C2` and `P16-C3` Run 2 `NOT_RUN`).

## Factual summary

On the same host, library SHA (`d3426cd4`), and seeds as #2227, the §320 betting confidence sequence halves the fixed-`D = 400` `regret_bound` across all four cases (ratios `0.489×–0.496×`). In the doubling-rule runs (`P16-C1` and `P16-C5`), `betting` certifies 100% of seeds at both `ε = 0.05` and `ε = 0.02`, cutting median `draws_used` by **2×** at `ε = 0.05` (`800` vs `1600`) and **4×** at `ε = 0.02` (`1600` vs `6400`), and reducing total CPU time for those doubling runs by `2.68×–4.74×`.
