# P16 W95 / S RQ2 — §318 certificate on P16 MC-mass decisions C1–C3, C5 (#2227)

- **Library SHA:** `dfd9cff696f01554a20f808d4396b6c916fea50f` (`main`, after PR #2232 merged)
- **Host:** `AMD Ryzen 7 4800H with Radeon Graphics`, `Windows-11-10.0.26300-SP0`, Python `3.14.6`, torch `2.15.0+cpu`
- **Protocol:** `graph_mass_allocation(..., step=5, starts=None, alpha=0.05)` with CRN seed rule `7_000_000 + seed`, `draws = 400`, doubling cap `400 * 2^6 = 25600`.
- **Combined wall time:** `962.948 s` (16.0 min; `P16-C1`: `123.372 s`, `P16-C5`: `674.411 s`, `P16-C2/C3` fixed: `165.165 s`).

## Run 1 — Fixed `D = 400`, `alpha = 0.05`

| Case | `k` (seeds) | Envelope `N` | Median `regret_bound` | Max `regret_bound` | Total CPU (s) |
|---|---:|---:|---:|---:|---:|
| `P16-C1` | 20 (`0–19`) | 31 | `0.141404` | `0.160199` | `16.670` |
| `P16-C2` | 5 (`0–4`) | 31 | `0.141343` | `0.144946` | `228.957` |
| `P16-C3` | 5 (`0–4`) | 73 | `0.172583` | `0.186817` | `192.668` |
| `P16-C5` | 5 (`0–4`) | 31 | `0.135623` | `0.141553` | `75.923` |

## Run 2 — §318 (d) doubling rule (`alpha = 0.05`, cap `25600`)

| Case | `eps` | `k` | Certified | Median `draws_used` | Max `draws_used` | Median `regret_bound` | Max `regret_bound` | Total CPU (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `P16-C1` | `0.05` | 20 | `20/20 (100%)` | `1600` | `3200` | `0.044215` | `0.049808` | `153.152` |
| `P16-C1` | `0.02` | 20 | `20/20 (100%)` | `6400` | `6400` | `0.014577` | `0.019874` | `490.833` |
| `P16-C2` | `0.05` | 0 | `NOT_RUN` | — | — | — | — | — |
| `P16-C2` | `0.02` | 0 | `NOT_RUN` | — | — | — | — | — |
| `P16-C3` | `0.05` | 0 | `NOT_RUN` | — | — | — | — | — |
| `P16-C3` | `0.02` | 0 | `NOT_RUN` | — | — | — | — | — |
| `P16-C5` | `0.05` | 5 | `5/5 (100%)` | `1600` | `3200` | `0.042817` | `0.045860` | `632.380` |
| `P16-C5` | `0.02` | 5 | `5/5 (100%)` | `6400` | `6400` | `0.012299` | `0.016704` | `2361.399` |

*Time-cap note:* `P16-C2` and `P16-C3` Run 2 at `eps = 0.05` ran for >12 min without completing `k = 1` (fixed `D = 400` alone takes ~45.8 s / 38.5 s per seed on average) and were cancelled per the 30-min CPU cap.

## Pre-registered predictions

- **R1** (median `regret_bound > 0.05` at `D = 400` in every case): **HIT** (`0.141404`, `0.141343`, `0.172583`, `0.135623`).
- **R2** (`eps = 0.05` certifies `≥ 50%` of seeds in `≥ 2` of 4 cases within cap): **HIT** (`P16-C1`: `20/20 = 100%`, `P16-C5`: `5/5 = 100%`).
