# P16 W95 / RQ2: MC expected-posterior-mass allocation on tanh P16-C5 (#2165)

- **Library SHA:** `68b732d7b9b2ea71e4e7d057f916b8b77def1427`
- **Host:** AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD, Windows-11-10.0.26300-SP0, Python 3.14.6, torch 2.15.0+cpu
- **Config:** D = 400, step = 5, max_greedy = 10, workers = 8
- **Runtime:** wall 743.47 s, CPU 5216.47 s (mean evals/seed 76.8, mean greedy steps 1.38)

## P16-C5 (tanh, n = 100, 100 seeds)

| Policy | True-graph mass | MAP = true | log BF | vs `random` (Δ ± SE, z) | vs `rate_two_stage` (Δ ± SE, z) |
|---|---:|---:|---:|---:|---:|
| `observational` | 0.2382 ± 0.0126 | 0.28 | -0.616 ± 0.092 | -0.0175 ± 0.0106 (-1.65) | -0.0071 ± 0.0086 (-0.82) |
| `random` | 0.2557 ± 0.0155 | 0.31 | -0.608 ± 0.108 | +0.0000 ± 0.0000 (+0.00) | +0.0104 ± 0.0120 (+0.87) |
| `rate_oracle` | 0.2701 ± 0.0167 | 0.31 | -0.520 ± 0.100 | +0.0144 ± 0.0080 (+1.79) | +0.0249 ± 0.0127 (+1.96) |
| `rate_two_stage` | 0.2453 ± 0.0145 | 0.26 | -0.667 ± 0.098 | -0.0104 ± 0.0120 (-0.87) | +0.0000 ± 0.0000 (+0.00) |
| `posterior_rate_two_stage` | 0.2487 ± 0.0142 | 0.26 | -0.588 ± 0.095 | -0.0070 ± 0.0110 (-0.63) | +0.0035 ± 0.0055 (+0.63) |
| `mc_mass_two_stage` | 0.2627 ± 0.0152 | 0.27 | -0.567 ± 0.095 | +0.0070 ± 0.0111 (+0.63) | +0.0174 ± 0.0084 (+2.08) |
| `mc_mass_greedy` | 0.2556 ± 0.0143 | 0.26 | -0.559 ± 0.094 | -0.0001 ± 0.0121 (-0.01) | +0.0104 ± 0.0072 (+1.44) |

## Winner's-curse check (fresh CRN, seed `8_000_000 + seed`, D = 400)

- `mc_mass_two_stage` − `balanced`: **+0.01218 ± 0.00102**
- `mc_mass_greedy` − `balanced`: **+0.01008 ± 0.00108**

## Predictions

- **P1 (W26 G2, z ≥ +2 vs `rate_two_stage`):** **HIT**
- **P2 (no loss vs `random`, z > −2 for both):** **HIT**
- **P3 (fresh-CRN gain > 0 in mean):** **HIT**
