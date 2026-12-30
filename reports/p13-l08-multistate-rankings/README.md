# P13 / L08 — Multi-State (K = 3, 4) TV Ambiguity M vs W Ranking Disagreements (#2517)

## Question & Decision
- **Decision:** **GENERAL** — `sign(M) != sign(W)` reaches `40.00%` in the top TV radius bin for `K = 3` (`33.33%` overall) and `26.00%` for `K = 4` (`22.00%` overall), well above the `5%` threshold. The #2512 ranking disagreement is **not** a two-state artefact.
- **Git SHA (`probe.py`):** `00952b753e5b25f6ec27f90d766a96faf52ebe34`.
- **Host:** Windows-11-10.0.26300-SP0, AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD, Python 3.14.6, torch 2.15.0+cpu, SciPy 1.18.1. Wall: `306.0789 s`, summed CPU: `349.4375 s`.
- **Seeds:** K = 3 `34400..34549` (150 instances), K = 4 `34550..34599` (50 instances), O1 K = 2 `35400..35449` (50 instances); 51 radii `j/50, j = 0..50`.

## K = 3 States (150 Instances x 51 Radii)
- Total `(instance, eps)` pairs: `7650` · overall `M != W`: `33.33%` · max bin `M != W`: `40.00%` · overall `M != H`: `21.08%`.

| Bin | `eps` range | Pairs | `M != W` | `M != W` % | `M != W` ties | `M != H` | `M != H` % | `M != H` ties |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | `[0.0, 0.1)` | 750 | 47 | 6.27% | 15 | 25 | 3.33% | 15 |
| 1 | `[0.1, 0.2)` | 750 | 161 | 21.47% | 21 | 76 | 10.13% | 17 |
| 2 | `[0.2, 0.3)` | 750 | 216 | 28.80% | 25 | 130 | 17.33% | 20 |
| 3 | `[0.3, 0.4)` | 750 | 268 | 35.73% | 21 | 175 | 23.33% | 16 |
| 4 | `[0.4, 0.5)` | 750 | 298 | 39.73% | 20 | 193 | 25.73% | 15 |
| 5 | `[0.5, 0.6)` | 750 | 300 | 40.00% | 20 | 195 | 26.00% | 15 |
| 6 | `[0.6, 0.7)` | 750 | 300 | 40.00% | 20 | 195 | 26.00% | 15 |
| 7 | `[0.7, 0.8)` | 750 | 300 | 40.00% | 20 | 195 | 26.00% | 15 |
| 8 | `[0.8, 0.9)` | 750 | 300 | 40.00% | 20 | 195 | 26.00% | 15 |
| 9 | `[0.9, 1.0]` | 900 | 360 | 40.00% | 24 | 234 | 26.00% | 18 |

## K = 4 States (50 Instances x 51 Radii)
- Total `(instance, eps)` pairs: `2550` · overall `M != W`: `22.00%` · max bin `M != W`: `26.00%` · overall `M != H`: `21.73%`.

| Bin | `eps` range | Pairs | `M != W` | `M != W` % | `M != W` ties | `M != H` | `M != H` % | `M != H` ties |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | `[0.0, 0.1)` | 250 | 21 | 8.40% | 25 | 11 | 4.40% | 25 |
| 1 | `[0.1, 0.2)` | 250 | 58 | 23.20% | 28 | 37 | 14.80% | 25 |
| 2 | `[0.2, 0.3)` | 250 | 65 | 26.00% | 28 | 55 | 22.00% | 25 |
| 3 | `[0.3, 0.4)` | 250 | 63 | 25.20% | 25 | 61 | 24.40% | 25 |
| 4 | `[0.4, 0.5)` | 250 | 61 | 24.40% | 25 | 59 | 23.60% | 25 |
| 5 | `[0.5, 0.6)` | 250 | 60 | 24.00% | 25 | 60 | 24.00% | 25 |
| 6 | `[0.6, 0.7)` | 250 | 57 | 22.80% | 25 | 63 | 25.20% | 25 |
| 7 | `[0.7, 0.8)` | 250 | 55 | 22.00% | 25 | 65 | 26.00% | 25 |
| 8 | `[0.8, 0.9)` | 250 | 55 | 22.00% | 25 | 65 | 26.00% | 25 |
| 9 | `[0.9, 1.0]` | 300 | 66 | 22.00% | 30 | 78 | 26.00% | 30 |

## Oracles
- **O1 (K = 2 embedding, 50 instances x 51 radii, exact LP vs §334 closed forms):** PASS (`max_err = 5.690e-16 <= 1e-9`).
- **O2 (§334(d) `M <= W + 1e-9` on all K = 2, 3, 4 pairs):** PASS (`0` violations).
- **O3 (`torchoed.criteria.decision.robust_evsi(..., ambiguity='tv')` brackets `V_d, V_e, V_no` on instances `0..19` at `eps in (0, 0.1, 0.2, 0.4)`):** PASS (`0` violations, `max_err = 8.882e-16`).
- **O4 (every HiGHS LP returns status 0 optimal):** PASS (`0` non-optimal solves).

## Next Question
An API specification for a W-type (worst-case difference) comparison next to `robust_evsi` (to be written by the Architect from this report).
