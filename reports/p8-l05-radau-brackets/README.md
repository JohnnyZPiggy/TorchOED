# P8 / L05 — Adaptive §337 Gauss–Radau Lanczos Brackets vs A-Priori and §336(d) Series (#2523)

## Question
On the frozen bases (`B1`, `B2`, `L1`, `L2`, 49 swap neighbours at `r = 4`, 16 common Rademacher probes), how many Lanczos steps does the adaptive §337 rule (`R_u - R_l <= eta = eps/16`) need per probe compared with the a-priori bound `K(eta)` of §337(b) and the truncated log series `K_series` of §336(d) (`docs/P8_GATE.md` L154), and what is the total matvec saving for the §337(c) paired difference?

## Decision
- **Decision:** **RADAU-GO** — total adaptive matvecs are `<= 4.781e-04` of the §336(d) series on `L1` and `<= 2.046e-07` on `L2` at both `eps in (0.5, 0.1)` (well below the `0.1` bar), with O1–O4 all PASS.
- **Git SHA (`probe.py`):** `ed80e5f0363a745f213138a0287c45702f9e1d11`.
- **Host:** Windows-11-10.0.26300-SP0, AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD, Python 3.14.6, torch 2.15.0+cpu. Wall: `69.4597 s`, summed CPU: `535.3594 s`.
- **Seeds:** probes `33700`, swaps `100000 + 10000*f + 1000*q + j (r=4, j=1..49)`.

## Inputs, §337 Used & Method
- **Inputs (frozen, float64, CPU):** Bases `B1`, `B2`, `L1`, `L2` imported from `make_base` of `reports/p8-l05-lowrank-differences/probe.py`; 49 `r = 4` swap neighbours (`j = 1..49`); `X in {A = I + H_0, Q = I + H_j}`, `l = 1`, certified trace upper bound `u = max(u_A, u_Q)` with `u_X = 1 + sigma^{-2} sum_{a in S} ||u_a||^2`; 16 common Rademacher probes (`seed = 33700`); `eps in {0.5, 0.1}`, `eta = eps / 16` per matrix (pair width `<= eps / 8`).
- **Gate formulas used:** §337(a)–(c) for Radau lower/upper endpoints `R_l, R_u`, a-priori step bound `K(eta)` (`q = (sqrt(u/l)-1)/(sqrt(u/l)+1)`), and paired difference bracket `[R_l(Q) - R_u(A), R_u(Q) - R_l(A)]`; §336(d) (`docs/P8_GATE.md` L154) for `K_series` (smallest `K` with `r^{K+1}/((K+1)(1-r)) <= eps/(16n)`, `r = 1 - l/u`).
- **Method:** Matrix-free Lanczos with DGKS double full reorthogonalisation (`X v = v + sigma^{-2} U_S (U_S^T v)`), stopping at the first `K` with `R_u - R_l <= eta` or exact breakdown (`beta_K <= 1e-12` or `K = n`). Truth `z^T (log Q - log A) z` computed by dense `eigh`.

## Results per `(base, eps)` (49 Neighbours x 16 Common Probes = 784 Pair Evaluations)
| Base | `eps` | `kappa` (med) | `K_adapt` med / max | `K(eta)` med / max | `K_series` med / max | Matvecs (adapt) | Matvecs (a-priori) | Matvecs (series) | Adapt / Series | Adapt / A-priori | Max pair width | Breakdowns (A / Q) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | 0.5 | 3.856e+03 | 7.0 / 8 | 50 / 50 | 21769 / 24554 | 11024 | 78400 | 34557056 | 3.190e-04 | 1.406e-01 | 5.3912e-02 | 0 / 0 |
| B1 | 0.1 | 3.856e+03 | 8.0 / 9 | 50 / 50 | 27126 / 30596 | 11996 | 78400 | 43060288 | 2.786e-04 | 1.530e-01 | 1.2165e-02 | 0 / 0 |
| B2 | 0.5 | 5.493e+04 | 10.0 / 10 | 50 / 50 | 310146 / 364557 | 15233 | 78400 | 496065472 | 3.071e-05 | 1.943e-01 | 4.3810e-02 | 588 / 547 |
| B2 | 0.1 | 5.493e+04 | 10.0 / 10 | 50 / 50 | 386461 / 454261 | 15504 | 78400 | 618128416 | 2.508e-05 | 1.978e-01 | 6.1709e-03 | 735 / 660 |
| L1 | 0.5 | 1.986e+03 | 8.0 / 8 | 132 / 132 | 16404 / 16420 | 12301 | 206976 | 25726848 | 4.781e-04 | 5.943e-02 | 6.0539e-02 | 0 / 0 |
| L1 | 0.1 | 1.986e+03 | 8.0 / 9 | 150 / 150 | 19279 / 19297 | 13091 | 235200 | 30235840 | 4.330e-04 | 5.566e-02 | 1.2098e-02 | 0 / 0 |
| L2 | 0.5 | 2.153e+07 | 36.0 / 39 | 1000 / 1000 | 177844734 / 178237809 | 57068 | 1568000 | 278938360448 | 2.046e-07 | 3.640e-02 | 6.1273e-02 | 0 / 0 |
| L2 | 0.1 | 2.153e+07 | 39.0 / 42 | 1000 / 1000 | 209013370 / 209475333 | 61331 | 1568000 | 327824419008 | 1.871e-07 | 3.911e-02 | 1.2147e-02 | 0 / 0 |

## Oracles
- **O1 (validity: truth in `[L - 1e-9*max(1,|truth|), U + 1e-9*max(1,|truth|)]` on all 6272 evaluations):** PASS (`violations = 0`, `max_margin = 5.486e-10`).
- **O2 (a-priori bound `K_adapt <= K(eta)` on every evaluation):** PASS (`violations = 0`).
- **O3 (§337(e) exact example `X = diag(1, 4), z = (1, 1)`):** PASS (`K=1: R_l = 0.0, R_u = 2.772589 (= 2 log 4)`; `K=2: broken = True, G = 1.386294 (= log 4)`).
- **O4 (B1/B2 Gauss value at `K_adapt` within reported width of truth):** PASS (`violations = 0`, `max_excess = 5.486e-10`).

## Status Labels
- **PROVED:** §337(a)–(c) exact-arithmetic Gauss–Radau bracket, explicit width bound `K(eta)`, and paired-difference interval.
- **OBSERVED:** Adaptive Radau matvec counts (`K_adapt` median `8–9` on `L1`, `36–39` on `L2`), ratios vs `K(eta)` (`0.036–0.059` on `L1`/`L2`) and vs `K_series` (`1.871e-07–4.781e-04`), and `0` O1–O4 violations on this host.
- **CONDITIONAL:** Per §337(d), float64 Lanczos with full reorthogonalisation is not an interval-arithmetic certificate (`||V^T V - I||` is not rigorously enclosed in interval arithmetic).

## Next Question
Replace the §336(d) log series by §337 adaptive Gauss–Radau brackets in the hybrid cost probe (an update of `reports/p8-l05-hybrid-cost/`, after #2516 merges) and specify `lanczos_steps="adaptive"` for `sensor_logdet_bounds` (Architect API spec).
