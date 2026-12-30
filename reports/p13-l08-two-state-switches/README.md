# P13 / L08 — Two-State Robust Decision Design: Switch Bounds, M/W/H Rankings, and `robust_evsi` Oracle (#2503)

## Decisions
- **Switch bounds (§334 (b)):** **NOT ATTAINED** (`attained_diff = 0`, `attained_single = 0` across 2000 instances / 4000 single-experiment checks; max `count - bound = -1` in both cases). Next question: sharp switch bounds (`[Math]` #2504, already opened by the Architect).
- **Ranking disagreement (M vs W):** **RANKING-RELEVANT** (`max_bin_mw_dis_frac = 0.230495` >= `0.05`; overall M vs W disagreement `0.179630`, overall M vs H disagreement `0.138033`, `100.0%` of strict M < 0 < W explained by §334 (d)). Next question: which criterion (robust-value difference M vs worst-case difference W) the library should expose for decision-focused design.
- **Git SHA (`probe.py` + `docs/P13_GATE.md`):** `f8209fe55eaf35d849ce6abfe410b58a6d1c8d6e` · **Seeds:** `33400..35399 (2000 instances)`.
- **Host:** Windows-11-10.0.26300-SP0, AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD, Python 3.14.6, torch 2.15.0+cpu. Wall: `38.4545 s`, summed CPU: `142.1406 s`.

## Metric 1: Switch Count Distribution (`count - bound`)
| `count - bound` | `N_d - N_e` (bound `m_d + m_e + 1`) | `N_d`, `N_e` (bound `m_d + 2`) |
|---:|---:|---:|
| -9 | 8 | 0 |
| -8 | 72 | 0 |
| -7 | 200 | 0 |
| -6 | 365 | 198 |
| -5 | 517 | 729 |
| -4 | 465 | 1161 |
| -3 | 334 | 1742 |
| -2 | 36 | 159 |
| -1 | 3 | 11 |

## Metric 2: Ranking Disagreement Across 10 TV Radius Bins (`total_pairs = 4002000`)
| Bin | `n` | `sign(M) != sign(W)` | Frac M vs W | Ties (M,W) | `sign(M) != sign(H)` | Frac M vs H | Ties (M,H) | `M < 0 < W` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `[0.0, 0.1)` | 400000 | 15942 | 0.039855 | 16197 | 13894 | 0.034735 | 16816 | 15942 |
| `[0.1, 0.2)` | 400000 | 40242 | 0.100605 | 16374 | 33322 | 0.083305 | 16817 | 40242 |
| `[0.2, 0.3)` | 400000 | 60819 | 0.152048 | 16168 | 48037 | 0.120093 | 16809 | 60819 |
| `[0.3, 0.4)` | 400000 | 72618 | 0.181545 | 15542 | 55652 | 0.139130 | 16802 | 72618 |
| `[0.4, 0.5)` | 400000 | 79750 | 0.199375 | 15693 | 61346 | 0.153365 | 16805 | 79750 |
| `[0.5, 0.6)` | 400000 | 84661 | 0.211652 | 15433 | 64506 | 0.161265 | 16800 | 84661 |
| `[0.6, 0.7)` | 400000 | 89221 | 0.223052 | 14524 | 67554 | 0.168885 | 16801 | 89221 |
| `[0.7, 0.8)` | 400000 | 91196 | 0.227990 | 13721 | 68981 | 0.172453 | 16800 | 91196 |
| `[0.8, 0.9)` | 400000 | 91771 | 0.229428 | 13566 | 69368 | 0.173420 | 16800 | 91771 |
| `[0.9, 1.0]` | 402000 | 92659 | 0.230495 | 13467 | 69747 | 0.173500 | 16884 | 92659 |

## Metric 3 & Oracles
- **O1 (§334 (f) exact oracle, TV 0.1 -> `17/100`):** PASS.
- **O2 (§334 (c) EVSI example & §334 (d) M/W/H examples exact):** PASS (`O2_c=True`, `O2_d=True`).
- **O3 (no instance above §334 (b) switch bounds):** PASS (`0` violations).
- **O4 (`robust_evsi` TV LP cross-check on instances 0..99, radii `[0.0, 0.05, 0.1, 0.2, 0.4]`):** PASS (`0` violations, `max_err = 4.441e-16 <= 1e-9`).
