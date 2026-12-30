# P8 / L04 — Library `sensor_gap_bound` with §198(d) Quadratic Interval (#2491)

## Question & Decision
- **Decision:** **MEASURED_IMPROVEMENT** (O1=0 violations, O2=0 violations, gradient containment passes, and on S3 the new library reaches excess <= 1e-2 at `cg_tol` = 1e-5..1e-10 while the base library never reaches it).
- **Head SHA (measured `run.py`):** `d1176848814c5e305cfc64796e6587b3da7495eb` · **Base SHA:** `b90d21e64fa3c4c2af659167036ec88c33ca1bc6`.
- **Host:** Windows-11-10.0.26300-SP0, AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD, Python 3.14.6, torch 2.15.0+cpu. Wall: `29.2598 s`, summed CPU: `121.2812 s`.
- **Reference `G(w)`:** Computed from the big-side dense solve `B = I + sigma^-2 U diag(w) U^T`, `X = solve(B, U)`, `g = sigma^-2 (U*X).sum(0)` because the small-side Woodbury subtraction cancels at `sigma^-2 = 1e4` (losing ~5 digits on S3).

## Reference `G(w)` Comparison
| Case | n | m | k | sigma | `G_big(w)` | `G_small(w)` | `G_small - G_big` |
|---|---:|---:|---:|---:|---:|---:|---:|
| S2 | 8 | 12 | 3 | 0.707107 | 9.262757331960e-04 | 9.262757331889e-04 | -7.105e-15 |
| S3 | 200 | 300 | 10 | 0.01 | 9.894261306727e-04 | 9.894262192347e-04 | 8.856e-11 |

## Headline: Excess Targets `tau in {1e-2, 1e-4, 1e-6}`
| Case | Target `tau` | Base `cg_tol` | Base matvecs | New `cg_tol` | New matvecs | New excess |
|---|---:|---:|---:|---:|---:|---:|
| S2 | 1e-02 | 1e-04 | 94 | 1e-02 | 68 | 1.997e-03 |
| S2 | 1e-04 | 1e-05 | 96 | 1e-03 | 87 | 3.164e-05 |
| S2 | 1e-06 | 1e-05 | 96 | 1e-04 | 94 | 1.011e-07 |
| S3 | 1e-02 | none | none | 1e-05 | 167705 | 1.170e-04 |
| S3 | 1e-04 | none | none | 1e-06 | 205042 | 1.195e-06 |
| S3 | 1e-06 | none | none | 1e-07 | 241374 | 1.147e-08 |

## Full Tolerance Sweep (`cg_max_iter = 1000`)
| Case | `cg_tol` | Matvecs | CG iters | Old gap | New gap | Old excess | New excess | O3 diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S2 | 1e-01 | 48 | 6 | 8.229540e+00 | 3.944327e-01 | 8.228614e+00 | 3.935064e-01 | 0.0e+00 |
| S2 | 1e-02 | 68 | 7 | 7.023772e-01 | 2.923291e-03 | 7.014509e-01 | 1.997016e-03 | 0.0e+00 |
| S2 | 1e-03 | 87 | 8 | 8.149438e-02 | 9.579197e-04 | 8.056810e-02 | 3.164401e-05 | 0.0e+00 |
| S2 | 1e-04 | 94 | 8 | 4.914935e-03 | 9.263768e-04 | 3.988660e-03 | 1.010622e-07 | 0.0e+00 |
| S2 | 1e-05 | 96 | 8 | 9.262758e-04 | 9.262757e-04 | 2.126122e-11 | -1.776357e-15 | 0.0e+00 |
| S2 | 1e-06 | 96 | 8 | 9.262758e-04 | 9.262757e-04 | 2.126122e-11 | -1.776357e-15 | 0.0e+00 |
| S2 | 1e-07 | 96 | 8 | 9.262758e-04 | 9.262757e-04 | 2.126122e-11 | -1.776357e-15 | 0.0e+00 |
| S2 | 1e-08 | 96 | 8 | 9.262758e-04 | 9.262757e-04 | 2.126122e-11 | -1.776357e-15 | 0.0e+00 |
| S2 | 1e-09 | 96 | 8 | 9.262758e-04 | 9.262757e-04 | 2.126122e-11 | -1.776357e-15 | 0.0e+00 |
| S2 | 1e-10 | 96 | 8 | 9.262758e-04 | 9.262757e-04 | 2.126122e-11 | -1.776357e-15 | 0.0e+00 |
| S3 | 1e-01 | 7556 | 46 | 2.326409e+05 | 2.219808e+04 | 2.326409e+05 | 2.219808e+04 | 0.0e+00 |
| S3 | 1e-02 | 44025 | 204 | 2.257179e+04 | 2.092940e+02 | 2.257178e+04 | 2.092930e+02 | 0.0e+00 |
| S3 | 1e-03 | 89026 | 344 | 2.458916e+03 | 2.151627e+00 | 2.458915e+03 | 2.150638e+00 | 0.0e+00 |
| S3 | 1e-04 | 128200 | 466 | 3.560668e+02 | 2.234700e-02 | 3.560658e+02 | 2.135757e-02 | 0.0e+00 |
| S3 | 1e-05 | 167705 | 609 | 3.462103e+01 | 1.106460e-03 | 3.462004e+01 | 1.170342e-04 | 0.0e+00 |
| S3 | 1e-06 | 205042 | 726 | 3.475593e+00 | 9.906208e-04 | 3.474603e+00 | 1.194654e-06 | 0.0e+00 |
| S3 | 1e-07 | 241374 | 845 | 3.545785e-01 | 9.894376e-04 | 3.535891e-01 | 1.147191e-08 | 0.0e+00 |
| S3 | 1e-08 | 273224 | 951 | 3.390992e-02 | 9.894262e-04 | 3.292049e-02 | 9.245582e-11 | 0.0e+00 |
| S3 | 1e-09 | 299882 | 1000 | 3.149970e-02 | 9.894262e-04 | 3.051028e-02 | 3.998935e-11 | 0.0e+00 |
| S3 | 1e-10 | 300000 | 1000 | 3.167284e-02 | 9.894262e-04 | 3.068341e-02 | 3.998935e-11 | 0.0e+00 |

## Oracles
- **O1 (validity, `new_gap >= G_big(w) - 1e-12`):** PASS (`0` violations).
- **O1 sanity (gradient containment):** PASS (`max(grad_lower - g_big) = 5.329e-15 <= 1e-12`, `max(g_big - grad_upper) = 1.110e-15 <= 1e-12`).
- **O2 (monotonicity, `new_gap <= old_gap + 1e-12`):** PASS (`0` violations).
- **O3 (match to `reports/p8-l04-adaptive-gap/results.json` `gap_int` on this host):** PASS (`max_diff = 0.000e+00 <= 1e-10`).

## Next Question
Adaptive, safely screened CG on the sparse integer iterate (`sensor_round` output) at attainable excess tolerances (queued as #2492).
