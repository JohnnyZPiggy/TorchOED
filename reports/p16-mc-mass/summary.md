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

## P16-C1, P16-C2, P16-C3 (identity, 100 seeds, `--no-greedy`, #2180)

### P16-C1

- **Library SHA:** `f594efea771ef524f8997143c2c38d6305a8c348`
- **Host:** AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD, Windows-11-10.0.26300-SP0, Python 3.14.6, torch 2.15.0+cpu
- **Config:** D = 400, step = 5, workers = 8, `--no-greedy`
- **Runtime:** wall 150.00 s, CPU 904.34 s (mean evals/seed 12.8)

| Policy | True-graph mass | MAP = true | log BF | vs `random` (Δ ± SE, z) | vs `rate_two_stage` (Δ ± SE, z) |
|---|---:|---:|---:|---:|---:|
| `observational` | 0.4767 ± 0.0328 | 0.54 | 0.104 ± 0.190 | -0.0003 ± 0.0164 (-0.02) | -0.0050 ± 0.0140 (-0.36) |
| `random` | 0.4770 ± 0.0330 | 0.55 | 0.183 ± 0.191 | +0.0000 ± 0.0000 (+0.00) | -0.0047 ± 0.0138 (-0.34) |
| `rate_oracle` | 0.4864 ± 0.0334 | 0.55 | 0.227 ± 0.196 | +0.0094 ± 0.0088 (+1.06) | +0.0047 ± 0.0143 (+0.33) |
| `rate_two_stage` | 0.4817 ± 0.0333 | 0.55 | 0.173 ± 0.191 | +0.0047 ± 0.0138 (+0.34) | +0.0000 ± 0.0000 (+0.00) |
| `posterior_rate_two_stage` | 0.4861 ± 0.0337 | 0.54 | 0.213 ± 0.194 | +0.0091 ± 0.0138 (+0.66) | +0.0044 ± 0.0100 (+0.44) |
| `mc_mass_two_stage` | 0.5014 ± 0.0341 | 0.55 | 0.325 ± 0.200 | +0.0243 ± 0.0123 (+1.98) | +0.0196 ± 0.0101 (+1.95) |
| `mc_mass_greedy` | NOT_RUN (cost; #2180 ruling) | — | — | — | — |

- **Winner's-curse check (fresh CRN, seed `8_000_000 + seed`, D = 400):** `mc_mass_two_stage` − `balanced` = **+0.01206 ± 0.00152**; `mc_mass_greedy` = NOT_RUN (cost; #2180 ruling).
- **Predictions:** P4 (no loss vs `random`, z > −2) = **HIT**; P5 (z ≥ 0 vs `rate_two_stage`) = **HIT**.

### P16-C2

- **Library SHA:** `f594efea771ef524f8997143c2c38d6305a8c348`
- **Host:** AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD, Windows-11-10.0.26300-SP0, Python 3.14.6, torch 2.15.0+cpu
- **Config:** D = 400, step = 5, workers = 8, `--no-greedy`
- **Runtime:** wall 1367.29 s, CPU 9658.99 s (mean evals/seed 31.9)

| Policy | True-graph mass | MAP = true | log BF | vs `random` (Δ ± SE, z) | vs `rate_two_stage` (Δ ± SE, z) |
|---|---:|---:|---:|---:|---:|
| `observational` | 0.4996 ± 0.0324 | 0.58 | 0.169 ± 0.196 | -0.0090 ± 0.0123 (-0.73) | +0.0040 ± 0.0096 (+0.42) |
| `random` | 0.5086 ± 0.0342 | 0.55 | 0.237 ± 0.205 | +0.0000 ± 0.0000 (+0.00) | +0.0130 ± 0.0123 (+1.06) |
| `rate_oracle` | 0.4970 ± 0.0333 | 0.56 | 0.146 ± 0.197 | -0.0116 ± 0.0091 (-1.28) | +0.0014 ± 0.0113 (+0.12) |
| `rate_two_stage` | 0.4956 ± 0.0333 | 0.58 | 0.125 ± 0.198 | -0.0130 ± 0.0123 (-1.06) | +0.0000 ± 0.0000 (+0.00) |
| `posterior_rate_two_stage` | 0.5008 ± 0.0337 | 0.56 | 0.194 ± 0.201 | -0.0078 ± 0.0123 (-0.63) | +0.0052 ± 0.0054 (+0.96) |
| `mc_mass_two_stage` | 0.5060 ± 0.0343 | 0.58 | 0.195 ± 0.206 | -0.0026 ± 0.0112 (-0.23) | +0.0104 ± 0.0055 (+1.90) |
| `mc_mass_greedy` | NOT_RUN (cost; #2180 ruling) | — | — | — | — |

- **Winner's-curse check (fresh CRN, seed `8_000_000 + seed`, D = 400):** `mc_mass_two_stage` − `balanced` = **+0.01151 ± 0.00136**; `mc_mass_greedy` = NOT_RUN (cost; #2180 ruling).
- **Predictions:** P4 (no loss vs `random`, z > −2) = **HIT**; P5 (z ≥ 0 vs `rate_two_stage`) = **HIT**.

### P16-C3

- **Library SHA:** `f594efea771ef524f8997143c2c38d6305a8c348`
- **Host:** AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD, Windows-11-10.0.26300-SP0, Python 3.14.6, torch 2.15.0+cpu
- **Config:** D = 400, step = 5, workers = 8, `--no-greedy`
- **Runtime:** wall 1288.51 s, CPU 8897.60 s (mean evals/seed 56.3)

| Policy | True-graph mass | MAP = true | log BF | vs `random` (Δ ± SE, z) | vs `rate_two_stage` (Δ ± SE, z) |
|---|---:|---:|---:|---:|---:|
| `observational` | 0.4773 ± 0.0323 | 0.56 | 0.141 ± 0.184 | -0.0094 ± 0.0137 (-0.69) | -0.0307 ± 0.0111 (-2.76) |
| `random` | 0.4867 ± 0.0332 | 0.55 | 0.187 ± 0.186 | +0.0000 ± 0.0000 (+0.00) | -0.0213 ± 0.0170 (-1.25) |
| `rate_oracle` | 0.5057 ± 0.0343 | 0.57 | 0.290 ± 0.190 | +0.0189 ± 0.0112 (+1.69) | -0.0024 ± 0.0173 (-0.14) |
| `rate_two_stage` | 0.5080 ± 0.0340 | 0.61 | 0.257 ± 0.196 | +0.0213 ± 0.0170 (+1.25) | +0.0000 ± 0.0000 (+0.00) |
| `posterior_rate_two_stage` | 0.4991 ± 0.0338 | 0.60 | 0.199 ± 0.194 | +0.0123 ± 0.0163 (+0.76) | -0.0090 ± 0.0065 (-1.38) |
| `mc_mass_two_stage` | 0.5104 ± 0.0341 | 0.57 | 0.281 ± 0.194 | +0.0237 ± 0.0167 (+1.42) | +0.0024 ± 0.0084 (+0.29) |
| `mc_mass_greedy` | NOT_RUN (cost; #2180 ruling) | — | — | — | — |

- **Winner's-curse check (fresh CRN, seed `8_000_000 + seed`, D = 400):** `mc_mass_two_stage` − `balanced` = **+0.01436 ± 0.00152**; `mc_mass_greedy` = NOT_RUN (cost; #2180 ruling).
- **Predictions:** P4 (no loss vs `random`, z > −2) = **HIT**; P5 (z ≥ 0 vs `rate_two_stage`) = **HIT**.
