# P8 / L05 Probe: Shared-Base Woodbury Swap Brackets (§348) vs Per-Swap §338 (#2575)

## Question
1. Does the shared-base Woodbury scheme (§348) certify all 49 swaps of each frozen neighbourhood to difference width ≤ ε/8 using fewer total scalar-equivalent matvecs than the per-swap §338 first-order scheme of #2539 (`05bfdf5c`)?
2. Where does it fail (downdate margin `b = 1 - λ_max(U_WW) -> 0` or column count `p`)?

## Inputs and Method
- **Inputs:** imported `load_make_base` from `reports/p8-l05-second-order-swap/probe.py` (`05bfdf5c`, #2539) via `importlib` (not copied), rebuilding the exact 4 bases (`B1`, `B2`, `L1`, `L2`) × 49 swaps at `r = 4`, seeds `100000 + 10000*f + 1000*q + j` (`j = 1..49`), `ε ∈ {0.5, 0.1}`, target width `ε/8`. Baseline `mv1` and `t1_med` are read from `reports/p8-l05-second-order-swap/results.json`.
- **Math used:** `docs/P8_GATE.md` §348 (committed byte-identically; block SHA-256 `cd1fa4168bb0834d69c4e3b3d708d984d7600ebb70f62d8e81d33f69a20ed611`, whole-file SHA-256 `40c14a244a9619098247631de38bb0d32728a8a5f9679d8009da18267b5c9bb0`).
- **Shared solve:** one unpreconditioned per-column CG solve (`x_0 = 0`, same variant as #2539) on `A_0 X = Z`, where `A_0 = I + σ⁻² U_S U_Sᵀ` and `Z = σ⁻¹ U_P` for the distinct column union `P = (∪_j R_j) ∪ (∪_j D_j)` of size `p = |P|`. Explicit residual `E = Z - A_0 X` is recomputed every iteration. Each swap bracket uses §348(b) with `ℓ = max((i), (ii), (iii))` and `u = log det(I + F(U))`. `t_0(ε)` is the first iteration where all 49 swaps have `b > 0` and width `≤ ε/8` (cap 2 000).
- **Accounting:** `mv_shared(ε) = 2 * p * t_0(ε)` (CG + explicit residual per column per iteration, matching #2539). Predicted ratio: `2 * r * N * t1_med / (p * t_0)` with `r = 4, N = 49`.
- **Run metadata:** `probe.py` git SHA `f63307982de46eb7a054ece60dc2c5d7dc538ed0` (clean tree, 201 lines ≤ 220), host `Windows-11-10.0.26300-SP0` / `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, torch `2.15.0+cpu`, wall `5.8688` s, summed CPU `37.5781` s.

## Results: Cost and Speedup

| Base | ε | p | t₀ | mv1 (#2539) | mv_shared | mv1 / mv_shared | t1_med | Pred ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | 0.5 | 74 | 7 | 3920 | 1036 | 3.7838× | 5 | 3.7838× |
| B1 | 0.1 | 74 | 8 | 3920 | 1184 | 3.3108× | 5 | 3.3108× |
| B2 | 0.5 | 74 | 9 | 3920 | 1332 | 2.9429× | 5 | 2.9429× |
| B2 | 0.1 | 74 | 9 | 3920 | 1332 | 2.9429× | 5 | 2.9429× |
| L1 | 0.5 | 315 | 5 | 7840 | 3150 | 2.4889× | 10 | 2.4889× |
| L1 | 0.1 | 315 | 6 | 9408 | 3780 | 2.4889× | 12 | 2.4889× |
| L2 | 0.5 | 309 | 48 | 49456 | 29664 | 1.6672× | 63 | 1.6650× |
| L2 | 0.1 | 309 | 50 | 53504 | 30900 | 1.7315× | 68 | 1.7253× |

## Diagnostics at t₀

| Base | ε | b_min | b_med | Active (i / ii / iii) | Last-to-pass count | Last-to-pass b range | Median width |
|---|---:|---:|---:|---|---:|---|---:|
| B1 | 0.5 | 1.210e-03 | 1.564e-03 | 98 / 0 / 0 | 49 | 1.210e-03 .. 2.137e-03 | 6.955e-03 |
| B1 | 0.1 | 1.210e-03 | 1.565e-03 | 90 / 6 / 2 | 11 | 1.265e-03 .. 2.106e-03 | 1.686e-05 |
| B2 | 0.5 | 6.388e-05 | 1.323e-04 | 84 / 3 / 11 | 49 | 6.388e-05 .. 1.862e-04 | 0.000e+00 |
| B2 | 0.1 | 6.388e-05 | 1.323e-04 | 84 / 3 / 11 | 49 | 6.388e-05 .. 1.862e-04 | 0.000e+00 |
| L1 | 0.5 | 9.547e-02 | 9.962e-02 | 98 / 0 / 0 | 49 | 9.547e-02 .. 1.042e-01 | 4.572e-02 |
| L1 | 0.1 | 9.582e-02 | 9.998e-02 | 98 / 0 / 0 | 49 | 9.582e-02 .. 1.048e-01 | 7.081e-03 |
| L2 | 0.5 | 1.866e-05 | 2.110e-05 | 98 / 0 / 0 | 18 | 1.866e-05 .. 2.565e-05 | 3.228e-02 |
| L2 | 0.1 | 1.871e-05 | 2.116e-05 | 98 / 0 / 0 | 48 | 1.871e-05 .. 2.570e-05 | 8.173e-03 |

## Oracles
- **O1 (containment, diff + in-block + out-block):** **PASS** (0 violations across all recorded `(t, swap)` with `b > 0`; max error `8.008e-12` ≤ `1e-9·max(1, |truth|)`).
- **O2 (Woodbury identity, `j = 1` per base):** **PASS** (max relative entry error `1.008e-10` ≤ `1e-9`).
- **O3 (§348(d) exact Fraction examples):** **PASS** (`F(L) = 9/10`, `F(Γ) = 1`, `F(U) = 7/6`; domain example `F(L) = -7/2` with fallback `0`, `F(U) = 11/2`).

## Epistemic Status
- **PROVED:** §348(a)–(c) sandwich, monotonicity, bracket validity, width bounds, and §348(e) scalar-equivalent matvec accounting in exact arithmetic.
- **OBSERVED:** On all 4 frozen bases (`B1`, `B2`, `L1`, `L2`) at both `ε ∈ {0.5, 0.1}`, all 49 swaps are certified without censoring (`t_0 ≤ 50`), with `mv1 / mv_shared` equal to `1.6672×` (`ε = 0.5`) and `1.7315×` (`ε = 0.1`) on `L2` (`p = 309`, `t_0 = 48 / 50`), and `2.4889×`–`3.7838×` on `B1`/`B2`/`L1`. Even though `L2` has small downdate margins (`b_min = 1.866e-05` / `1.871e-05`), unpreconditioned CG reaches the required residual within `t_0 = 48 / 50` steps (vs `t1_med = 63 / 68`), and lower bound `(i)` is active in 98/98 blocks on `L1` and `L2`.
- **CONDITIONAL:** Float64 evaluation without outward rounding is CONDITIONAL (exact-arithmetic bounds evaluated in IEEE 754 float64).

## Decision: **SHARED-GO**
By the pre-registered criterion, **SHARED-GO** holds: on `L2` at both `ε = 0.5` and `ε = 0.1`, all 49 swaps are certified (`t_0 = 48` and `50`, not censored), `mv1 / mv_shared` is `1.6672×` and `1.7315×` (both ≥ `1.25×`), and O1–O3 all PASS.

## Next Question Unlocked
Combine the shared-base Woodbury solve (§348) with the #2552 exact-rank Nyström preconditioner on `A_0` (one preconditioned block solve for all swaps), then add a `src/` option in `sensor_swap_bounds`.
