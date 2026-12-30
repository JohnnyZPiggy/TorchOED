# P8 / L05 Probe: Positive-Split Capacitance Brackets for Low-Rank Log-Det Differences (#2509)

## Question
In #2501 (`0abb352e`, decision MIXED), the indefinite capacitance bracket certified 25/32 rows but failed on 7 L2 rows where removed columns have leverage near 1 (`min|λ(E)| ≈ 2e-8` vs float64 CG residual floor `η ≈ 2e-8`). Does a positive split of the same determinant-lemma identity, where both capacitance blocks are `⪰ I`, certify all 32 rows, and at what matvec cost relative to #2501 and to the probe lower bound `P_lb`?

## Inputs and Host
- **Git SHA (measured `probe.py`):** `9a4e742d8a7f9672795de9f5bc57620792971b4c`
- **Host:** Windows-11-10.0.26300-SP0 · AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD · Python 3.14.6 · torch 2.15.0+cpu
- **Runtime:** wall `61.9214 s`, summed CPU `493.2031 s`
- **Parameters:** `N = 50`, `δ = 0.05`, `ε ∈ [0.5, 0.1]`, `τ ∈ [0.001, 1e-05, 1e-07, 1e-09, 1e-11]`
- **Bases & seeds:** imported unchanged from `reports/p8-l05-lowrank-differences/probe.py` (`make_base`, `cg_solve_batch`); seeds `{'B1': [5051, 5052], 'B2': [5053, 5054], 'L1': [5061, 5062], 'L2': [5063, 5064], 'swaps': '100000 + 10000*f + 1000*q + j'}`; `P_lb` and `M_det` read from `reports/p8-l05-lowrank-differences/results.json`.

## Facts Used (Classical; No New Mathematics)
- **F1′ (matrix determinant lemma; Harville 1997 §18.1):** with `A_{-j} = I + σ⁻² U_{S_0 \ out_j} U_{S_0 \ out_j}ᵀ ⪰ I` and `M_• = I_r + σ⁻² V_•ᵀ A_{-j}⁻¹ V_• ⪰ I_r` for `• ∈ {in, out}`, `D_j = log det M_in − log det M_out`.
- **F2 (Weyl; Bhatia 1997 Cor. III.2.6) & F3 (explicit true residual):** applied separately to the symmetrised `r × r` blocks `Ĝ_in`, `Ĝ_out` with `R_ab = max(‖u_a‖ ρ_b, ‖u_b‖ ρ_a)`, `η_• = σ⁻² ‖R_•‖_F`, where `ρ_b = ‖u_b − A_{-j} x_b‖₂` is recomputed explicitly at `reports/p8-l05-lowrank-differences/probe.py:74`.
- **Bracket:** `ℓ_• = Σ_i log max(1, μ̂_i − η_•)`, `u_• = Σ_i log(μ̂_i + η_•)` (no margin condition since `μ_i ≥ 1`), `D_j ∈ [L_j, U_j] = [ℓ_in − u_out, u_in − ℓ_out]`.

## Method
For each `(base, r)` and neighbour `j = 1..49`, `cg_solve_batch` solves `A_{-j} X = [V_in, V_out]` (`2r` columns) fresh per `τ ∈ {1e-3, 1e-5, 1e-7, 1e-9, 1e-11}`, stopping at the first `τ` where `max_j 0.5(U_j − L_j) ≤ ε/2` for both `ε ∈ {0.5, 0.1}`. Exact `D_j` is computed via dense `eigh` as in #2501. Matvecs are summed over all 49 neighbours.

## Results (All 32 Rows)

| Base | r | ε | τ* | M_split(τ*) | Cum. matvecs | Max half-width | Cert. regret | True regret | P_lb | ρ_split | M_det (#2501) | M_split / M_det |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | 1 | 0.5 | 1e-03 | 980 | 980 | 1.297e-13 | 1.732e-13 | 0.000e+00 | 2486350 | 3.942e-04 | 487 | 2.012 |
| B1 | 1 | 0.1 | 1e-03 | 980 | 980 | 1.297e-13 | 1.732e-13 | 0.000e+00 | 62158728 | 1.577e-05 | 487 | 2.012 |
| B1 | 2 | 0.5 | 1e-03 | 1759 | 1759 | 6.060e-04 | 5.951e-13 | 0.000e+00 | 4696834 | 3.745e-04 | 718 | 2.450 |
| B1 | 2 | 0.1 | 1e-03 | 1759 | 1759 | 6.060e-04 | 5.951e-13 | 0.000e+00 | 117420849 | 1.498e-05 | 718 | 2.450 |
| B1 | 4 | 0.5 | 1e-03 | 2744 | 2744 | 1.576e-12 | 1.979e-12 | 0.000e+00 | 4809753 | 5.705e-04 | 806 | 3.404 |
| B1 | 4 | 0.1 | 1e-03 | 2744 | 2744 | 1.576e-12 | 1.979e-12 | 0.000e+00 | 120122951 | 2.284e-05 | 806 | 3.404 |
| B1 | 8 | 0.5 | 1e-03 | 2352 | 2352 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 4972947 | 4.730e-04 | 872 | 2.697 |
| B1 | 8 | 0.1 | 1e-03 | 2352 | 2352 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 124200788 | 1.894e-05 | 872 | 2.697 |
| B2 | 1 | 0.5 | 1e-03 | 980 | 980 | 3.059e-08 | 8.171e-09 | 0.000e+00 | 4357225 | 2.249e-04 | 522 | 1.877 |
| B2 | 1 | 0.1 | 1e-03 | 980 | 980 | 3.059e-08 | 8.171e-09 | 0.000e+00 | 108930611 | 8.997e-06 | 534 | 1.835 |
| B2 | 2 | 0.5 | 1e-03 | 1764 | 1764 | 3.410e-08 | 1.741e-08 | 0.000e+00 | 7442371 | 2.370e-04 | 725 | 2.433 |
| B2 | 2 | 0.1 | 1e-03 | 1764 | 1764 | 3.410e-08 | 1.741e-08 | 0.000e+00 | 186059251 | 9.481e-06 | 725 | 2.433 |
| B2 | 4 | 0.5 | 1e-03 | 2744 | 2744 | 2.840e-09 | 2.520e-10 | 0.000e+00 | 9171087 | 2.992e-04 | 867 | 3.165 |
| B2 | 4 | 0.1 | 1e-03 | 2744 | 2744 | 2.840e-09 | 2.520e-10 | 0.000e+00 | 229110266 | 1.198e-05 | 883 | 3.108 |
| B2 | 8 | 0.5 | 1e-03 | 2352 | 2352 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 9054777 | 2.598e-04 | 956 | 2.460 |
| B2 | 8 | 0.1 | 1e-03 | 2352 | 2352 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 226203562 | 1.040e-05 | 996 | 2.361 |
| L1 | 1 | 0.5 | 1e-03 | 1176 | 1176 | 1.787e-03 | 3.445e-03 | 0.000e+00 | 315984 | 3.722e-03 | 1026 | 1.146 |
| L1 | 1 | 0.1 | 1e-03 | 1176 | 1176 | 1.787e-03 | 3.445e-03 | 0.000e+00 | 7899589 | 1.489e-04 | 1245 | 0.945 |
| L1 | 4 | 0.5 | 1e-03 | 4704 | 4704 | 2.620e-02 | 4.763e-02 | 0.000e+00 | 1234963 | 3.809e-03 | 5079 | 0.926 |
| L1 | 4 | 0.1 | 1e-03 | 4704 | 4704 | 2.620e-02 | 4.763e-02 | 0.000e+00 | 30874063 | 1.524e-04 | 5079 | 0.926 |
| L1 | 16 | 0.5 | 1e-05 | 25581 | 44282 | 5.084e-03 | 9.691e-03 | 0.000e+00 | 4851623 | 5.273e-03 | 15467 | 1.654 |
| L1 | 16 | 0.1 | 1e-05 | 25581 | 44282 | 5.084e-03 | 9.691e-03 | 0.000e+00 | 121290557 | 2.109e-04 | 15467 | 1.654 |
| L1 | 64 | 0.5 | 1e-05 | 92213 | 159174 | 7.755e-02 | 1.341e-01 | 0.000e+00 | 18875727 | 4.885e-03 | 36363 | 2.536 |
| L1 | 64 | 0.1 | 1e-07 | 116687 | 275861 | 7.870e-04 | 1.483e-03 | 0.000e+00 | 471893151 | 2.473e-04 | 39885 | 2.926 |
| L2 | 1 | 0.5 | 1e-03 | 6811 | 6811 | 5.917e-04 | 1.084e-03 | 0.000e+00 | 6623003 | 1.028e-03 | 10435 | 0.653 |
| L2 | 1 | 0.1 | 1e-03 | 6811 | 6811 | 5.917e-04 | 1.084e-03 | 0.000e+00 | 165575055 | 4.114e-05 | FAIL | — |
| L2 | 4 | 0.5 | 1e-03 | 26923 | 26923 | 8.629e-03 | 1.700e-02 | 0.000e+00 | 26009554 | 1.035e-03 | FAIL | — |
| L2 | 4 | 0.1 | 1e-03 | 26923 | 26923 | 8.629e-03 | 1.700e-02 | 0.000e+00 | 650238850 | 4.140e-05 | FAIL | — |
| L2 | 16 | 0.5 | 1e-03 | 101398 | 101398 | 1.328e-01 | 2.495e-01 | 0.000e+00 | 98584628 | 1.029e-03 | FAIL | — |
| L2 | 16 | 0.1 | 1e-05 | 122276 | 223674 | 1.355e-03 | 2.411e-03 | 0.000e+00 | 2464615690 | 4.961e-05 | FAIL | — |
| L2 | 64 | 0.5 | 1e-05 | 363590 | 666433 | 2.071e-02 | 3.956e-02 | 0.000e+00 | 323378556 | 1.124e-03 | FAIL | — |
| L2 | 64 | 0.1 | 1e-05 | 363590 | 666433 | 2.071e-02 | 3.956e-02 | 0.000e+00 | 8084463890 | 4.497e-05 | FAIL | — |

## Summary Highlights
- **Certification rate:** `32 / 32` rows certified (including all `7` previously failing L2 rows).
- **Cost ratio vs probe lower bound (`ρ_split = M_split / P_lb`):** range `[8.997e-06, 5.273e-03]` (all `≤ 0.01`).
- **Cost ratio vs #2501 (`M_split / M_det` over the 25 rows certified by #2501):** min `0.653`, median `2.433`, max `3.404`.

## Oracles
- **O1 (identity, dense `torch.linalg.solve` vs `eigh`):** **PASS** (`max_rel_err = 4.808e-10 <= 1e-8`).
- **O2 (bracket validity across all `j, base, r, ε, τ`):** **PASS** (`0` violations).
- **O3 (`λ_min(A_{-j}) >= 1 - 1e-10` small-side Gram + explicit residual):** **PASS** (`min λ_min = 1.000000000000`; residual recomputed at `reports/p8-l05-lowrank-differences/probe.py:74`).
- **O4 (B1/B2 #2501 certification decisions reproduced):** **PASS** (`0` mismatches across all 16 B1/B2 rows).

## Classification
- **PROVED:** The positive-split identity `D_j = log det M_in − log det M_out` with `M_• ⪰ I_r` (Harville 1997 §18.1) and Weyl eigenvalue brackets (Bhatia 1997 Cor. III.2.6) require no eigenvalue-margin condition.
- **OBSERVED:** All 32/32 tested rows certify both `ε ∈ {0.5, 0.1}` at `τ* ∈ {1e-3, 1e-5, 1e-7}` with `ρ_split ∈ [8.997e-06, 5.273e-03]` and `0` O2 violations.
- **CONDITIONAL:** Brackets are evaluated in IEEE-754 float64 without outward interval arithmetic.

## Decision
**SPLIT-CERTIFIES** — all 32/32 rows certify both `ε ∈ {0.5, 0.1}` with `ρ_split <= 0.01` (max `ρ_split = 5.273e-03`).

## Next Question
The deterministic positive-split route dominates probe lower bounds on swap neighbourhoods at all tested conditioning; the next step is certified `ε`-local optimality of swap-search outputs with these brackets ([Math] #2499).
