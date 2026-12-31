# P8 / L05: Exact-Rank Nyström Preconditioning Inside the Shared-Base §348 Swap Solve (#2585)

## Question
Does a single Frangella–Tropp–Udell Nyström preconditioner of `N₀ = σ⁻² U_S U_Sᵀ` (`ℓ = rank(U_S)`) inside the shared-base §348 block solve (`A₀ X = Z`) cut the shared total matvecs of #2581 (`29 664` / `30 900` on L2) by at least `2×`, setup included?

## Inputs
- **Bases & swaps:** B1, B2, L1, L2 via `load_make_base` from `reports/p8-l05-shared-base-woodbury/probe.py`, 49 swaps per base at `r = 4`, seeds `100000 + 10000*f + 1000*q + j` (`j = 1..49`), `ε ∈ {0.5, 0.1}`, target width `ε/8`.
- **Preconditioner:** `build_nystrom` and `apply_pinv` from `reports/p8-l05-amortised-precond/probe.py` (Nyström sketch seed `7000 + ell`, `μ = 1`), built once per base at `ℓ = rank(U_S)` (plus `ℓ ∈ {0, 64, 128}` on L2 for O2 reproduction and partial-rank diagnostics).
- **Baselines:** `mv_shared` from `reports/p8-l05-shared-base-woodbury/results.json` (#2581) and `mv1` from `reports/p8-l05-second-order-swap/results.json` (#2539).
- **Measured code:** `reports/p8-l05-shared-nystrom/probe.py` at git SHA `bbb6c7bfffaded56acc4654dbc01997fcc74ea98`.
- **Host & runtime:** `Windows-11-10.0.26300-SP0` / `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, torch `2.15.0+cpu`; wall `8.5955` s, summed CPU `59.2188` s.

## Math Used
- Gate §348 (`docs/P8_GATE.md`, via #2581): the bracket depends only on `X`, symmetrised `C = ZᵀX + XᵀZ − XᵀA₀X`, and `EᵀE` with explicit unpreconditioned residual `E = Z − A₀X`, so it remains valid for any PCG iterate `X`.
- Accounting: `mv_prec(ε) = ℓ + 2·p·t₀(ε)` (setup `ℓ` + 1 PCG matvec + 1 explicit-residual matvec per column per iteration).

## Method
Imported `load_make_base`, `schur_f`, `block_bracket_348` from `reports/p8-l05-shared-base-woodbury/probe.py` and `build_nystrom`, `apply_pinv` from `reports/p8-l05-amortised-precond/probe.py` via `importlib` without copying. Ran block PCG on `A₀X = Z` (`X₀ = 0`, cap `2000` iterations) and recorded the first iteration `t₀` certifying all 49 swaps at `width ≤ ε/8`.

## Results

| Base | `rank(U_S)` | `ℓ` | `ε` | `p` | `t₀` | `mv_prec` | `mv_shared` (#2581) | `mv1` (#2539) | `mv_shared / mv_prec` | `mv1 / mv_prec` | `b_min` | median width |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | 8 | 8 | `0.5` | 74 | 2 | 304 | 1036 | 3920 | `3.4079×` | `12.8947×` | `1.210e-03` | `0.000e+00` |
| B1 | 8 | 8 | `0.1` | 74 | 2 | 304 | 1184 | 3920 | `3.8947×` | `12.8947×` | `1.210e-03` | `0.000e+00` |
| B2 | 8 | 8 | `0.5` | 74 | 2 | 304 | 1332 | 3920 | `4.3816×` | `12.8947×` | `6.388e-05` | `0.000e+00` |
| B2 | 8 | 8 | `0.1` | 74 | 2 | 304 | 1332 | 3920 | `4.3816×` | `12.8947×` | `6.388e-05` | `0.000e+00` |
| L1 | 200 | 200 | `0.5` | 315 | 2 | 1460 | 3150 | 7840 | `2.1575×` | `5.3699×` | `9.588e-02` | `0.000e+00` |
| L1 | 200 | 200 | `0.1` | 315 | 2 | 1460 | 3780 | 9408 | `2.5890×` | `6.4438×` | `9.588e-02` | `0.000e+00` |
| L2 | 200 | 0 | `0.5` | 309 | 48 | 29664 | 29664 | 49456 | `1.0000×` | `1.6672×` | `1.866e-05` | `3.228e-02` |
| L2 | 200 | 0 | `0.1` | 309 | 50 | 30900 | 30900 | 53504 | `1.0000×` | `1.7315×` | `1.871e-05` | `8.173e-03` |
| L2 | 200 | 64 | `0.5` | 309 | 36 | 22312 | 29664 | 49456 | `1.3295×` | `2.2166×` | `1.866e-05` | `3.017e-02` |
| L2 | 200 | 64 | `0.1` | 309 | 38 | 23548 | 30900 | 53504 | `1.3122×` | `2.2721×` | `1.872e-05` | `5.451e-03` |
| L2 | 200 | 128 | `0.5` | 309 | 24 | 14960 | 29664 | 49456 | `1.9829×` | `3.3059×` | `1.864e-05` | `4.874e-02` |
| L2 | 200 | 128 | `0.1` | 309 | 26 | 16196 | 30900 | 53504 | `1.9079×` | `3.3035×` | `1.872e-05` | `4.233e-03` |
| L2 | 200 | 200 | `0.5` | 309 | 2 | 1436 | 29664 | 49456 | `20.6574×` | `34.4401×` | `1.873e-05` | `1.035e-02` |
| L2 | 200 | 200 | `0.1` | 309 | 3 | 2054 | 30900 | 53504 | `15.0438×` | `26.0487×` | `1.873e-05` | `0.000e+00` |

## Oracles
- **O1 (containment):** **PASS** — 0 violations across all recorded `(t, swap)` with `b > 0` on `diff`, `in`, and `out` brackets (`max_err = 5.671e-10`).
- **O2 (reproduction):** **PASS** — identity preconditioner (`ℓ = 0`) on L2 gives `t₀ = {'0.5': 48, '0.1': 50}` vs #2581 reference `{'0.5': 48, '0.1': 50}` (exact match).

## Epistemic Status
- **PROVED:** §348 brackets are valid for any iterate `X` (including PCG iterates) when evaluated from the explicit unpreconditioned residual `E = Z − A₀X` in exact arithmetic.
- **OBSERVED:** On L2 with exact-rank Nyström (`ℓ = 200`), all 49 swaps certify in `t₀ = 2` (`ε = 0.5`) and `t₀ = 3` (`ε = 0.1`), giving `mv_prec = 1436` / `2054` — speedups of `20.66×` / `15.04×` over unpreconditioned shared #2581 and `34.44×` / `26.05×` over per-swap #2539. Unlike per-swap preconditioning (#2552), partial ranks `ℓ ∈ {64, 128}` on L2 also accelerate the shared solve (`1.31–1.98×` vs #2581) because `A₀` matches the preconditioner target without downdate mismatch.
- **CONDITIONAL:** Numerical certification uses IEEE-754 `float64` arithmetic without outward rounding.

## Decision
**SHARED-PREC-GO** — on L2 at `ℓ = 200`, all 49 swaps are certified at both `ε` with `mv_shared / mv_prec = 20.6574×` (`ε = 0.5`) and `15.0438×` (`ε = 0.1`), both `≥ 2×`, with O1–O2 PASS.

## Next Question Unlocked
Per the pre-registered rule (`SHARED-PREC-GO`): specify a `src/` option `sensor_swap_bounds(shared_base=True, precond_rank=…)` implementing the §348 shared-base Woodbury bracket with Nyström preconditioning.
