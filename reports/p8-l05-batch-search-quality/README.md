# P8/L05 — Trajectory-Independent Quality of Certified Batch Swap Search (#2613 + A1)

## Question, inputs and method
- **Question:** Judged by trajectory-independent criteria (`Delta Psi_final` vs per-swap §338 `I` and dense greedy `D`, plus per-step choice regret and all-candidate choice bounds), does the exact-rank Nyström-preconditioned shared-solve search (`SP`) reach the same design quality as `I` and `D`?
- **Inputs:** Frozen bases `L1` and `L2`, candidate draws (`N = 49`, seeds `200000 + 10000*b + 1000*r + t`), preconditioner seed `7200`, accept rule, `cg_max_iter = 1000`, and methods `S0` / `SP` / `I` imported via `importlib` from `reports/p8-l05-batch-swap-search/probe.py` (no copy). New dense greedy reference `D` evaluates dense `slogdet` differences over the same `N = 49` candidates per step. Grid: `T = 8` on `L1, L2 x r in {1, 4} x cg_tol in {1e-4, 1e-8}`, plus `T = 20` on `L2 x r in {1, 4}, cg_tol = 1e-8` for `SP` and `D`.
- **Amendment A1 (binding):** All-candidate choice bound `C_t = max(0, max_{j in 1..49} U_j) - L_chosen` (`+inf` / `UNRESOLVED` if any candidate is uncertified; `L_chosen = 0` on stop), telescope oracle O3 (`|Delta Psi_final - sum_t a_t| <= 1e-9`), and exact rational witness O4 (`log(101/20) > 0`).
- **Run metadata:** `probe.py` git SHA `c1ee5183694b86c0aaa908519381bf3bf6a3766e`, host `Windows-11-10.0.26300-SP0` (`AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`), Python `3.14.6`, PyTorch `2.15.0+cpu`, `torch_threads=8`, wall `571.094 s`, summed CPU `4516.1406 s`.

## Tier 1 — T = 8 per-cell results (L1 and L2)

| Base | r | cg_tol | Method | Acc/Steps | Stop reason | dPsi_final | SP/I | SP/D | Regret max | Regret sum | Bound max (all) | Bound max (cert subset) | Unres | False imp | Matvecs | Wall (s) |
|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L1 | 1 | 1e-04 | D | 8/8 | completed | 0.959969 | — | — | 0.000e+00 | 0.000e+00 | — | — | 0 | 0 | 0 | 6.792 |
| L1 | 1 | 1e-04 | S0 | 8/8 | completed | 0.959969 | — | — | 0.000e+00 | 0.000e+00 | 8.214e-07 | 8.214e-07 | 0 | 0 | 10318 | 1.655 |
| L1 | 1 | 1e-04 | SP | 8/8 | completed | 0.959969 | 1.000000 | 1.000000 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 | 0 | 3811 | 1.172 |
| L1 | 1 | 1e-04 | I | 8/8 | completed | 0.959969 | — | — | 0.000e+00 | 0.000e+00 | 2.929e-04 | 2.929e-04 | 0 | 0 | 10876 | 12.784 |
| L1 | 1 | 1e-08 | D | 8/8 | completed | 0.959969 | — | — | 0.000e+00 | 0.000e+00 | — | — | 0 | 0 | 0 | 6.792 |
| L1 | 1 | 1e-08 | S0 | 8/8 | completed | 0.959969 | — | — | 0.000e+00 | 0.000e+00 | 3.553e-15 | 3.553e-15 | 0 | 0 | 17042 | 2.318 |
| L1 | 1 | 1e-08 | SP | 8/8 | completed | 0.959969 | 1.000000 | 1.000000 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 | 0 | 3811 | 1.175 |
| L1 | 1 | 1e-08 | I | 8/8 | completed | 0.959969 | — | — | 0.000e+00 | 0.000e+00 | 3.331e-08 | 3.331e-08 | 0 | 0 | 18036 | 19.773 |
| L1 | 4 | 1e-04 | D | 8/8 | completed | 2.201811 | — | — | 0.000e+00 | 0.000e+00 | — | — | 0 | 0 | 0 | 6.739 |
| L1 | 4 | 1e-04 | S0 | 8/8 | completed | 2.201811 | — | — | 0.000e+00 | 0.000e+00 | 2.568e-06 | 2.568e-06 | 0 | 0 | 35406 | 3.793 |
| L1 | 4 | 1e-04 | SP | 8/8 | completed | 2.201811 | 1.000000 | 1.000000 | 0.000e+00 | 0.000e+00 | 1.599e-14 | 1.599e-14 | 0 | 0 | 9187 | 2.100 |
| L1 | 4 | 1e-04 | I | 8/8 | completed | 2.201811 | — | — | 0.000e+00 | 0.000e+00 | 6.066e-03 | 6.066e-03 | 0 | 0 | 43672 | 16.147 |
| L1 | 4 | 1e-08 | D | 8/8 | completed | 2.201811 | — | — | 0.000e+00 | 0.000e+00 | — | — | 0 | 0 | 0 | 6.739 |
| L1 | 4 | 1e-08 | S0 | 8/8 | completed | 2.201811 | — | — | 0.000e+00 | 0.000e+00 | 1.421e-14 | 1.421e-14 | 0 | 0 | 59424 | 5.793 |
| L1 | 4 | 1e-08 | SP | 8/8 | completed | 2.201811 | 1.000000 | 1.000000 | 0.000e+00 | 0.000e+00 | 5.329e-15 | 5.329e-15 | 0 | 0 | 9829 | 2.189 |
| L1 | 4 | 1e-08 | I | 8/8 | completed | 2.201811 | — | — | 0.000e+00 | 0.000e+00 | 5.263e-07 | 5.263e-07 | 0 | 0 | 72136 | 24.388 |
| L2 | 1 | 1e-04 | D | 8/8 | completed | 2.818733 | — | — | 0.000e+00 | 0.000e+00 | — | — | 0 | 0 | 0 | 6.613 |
| L2 | 1 | 1e-04 | S0 | 0/1 | no_certified_improvement | 0.000000 | — | — | 3.969e-01 | 3.969e-01 | inf | 0.000e+00 | 1 | 0 | 6510 | 0.658 |
| L2 | 1 | 1e-04 | SP | 8/8 | completed | 2.818733 | 1.000000 | 1.000000 | 0.000e+00 | 0.000e+00 | 1.257e-02 | 1.257e-02 | 0 | 0 | 3981 | 1.232 |
| L2 | 1 | 1e-04 | I | 8/8 | completed | 2.818733 | — | — | 0.000e+00 | 0.000e+00 | 1.070e-04 | 1.070e-04 | 0 | 0 | 59574 | 61.180 |
| L2 | 1 | 1e-08 | D | 8/8 | completed | 2.818733 | — | — | 0.000e+00 | 0.000e+00 | — | — | 0 | 0 | 0 | 6.613 |
| L2 | 1 | 1e-08 | S0 | 8/8 | completed | 2.818733 | — | — | 0.000e+00 | 0.000e+00 | 3.781e-07 | 3.781e-07 | 0 | 0 | 73100 | 8.009 |
| L2 | 1 | 1e-08 | SP | 8/8 | completed | 2.818733 | 1.000000 | 1.000000 | 0.000e+00 | 0.000e+00 | 5.926e-08 | 5.926e-08 | 0 | 0 | 4524 | 1.320 |
| L2 | 1 | 1e-08 | I | 8/8 | completed | 2.818733 | — | — | 0.000e+00 | 0.000e+00 | 1.067e-08 | 1.067e-08 | 0 | 0 | 82560 | 83.681 |
| L2 | 4 | 1e-04 | D | 8/8 | completed | 5.531255 | — | — | 0.000e+00 | 0.000e+00 | — | — | 0 | 0 | 0 | 6.700 |
| L2 | 4 | 1e-04 | S0 | 0/1 | no_certified_improvement | 0.000000 | — | — | 5.857e-01 | 5.857e-01 | inf | 0.000e+00 | 1 | 0 | 21630 | 1.909 |
| L2 | 4 | 1e-04 | SP | 8/8 | completed | 5.239317 | 0.947220 | 0.947220 | 4.253e-02 | 4.253e-02 | 1.070e-01 | 1.070e-01 | 0 | 0 | 9696 | 1.870 |
| L2 | 4 | 1e-04 | I | 8/8 | completed | 5.531255 | — | — | 0.000e+00 | 0.000e+00 | 1.669e-03 | 1.669e-03 | 0 | 0 | 233512 | 72.831 |
| L2 | 4 | 1e-08 | D | 8/8 | completed | 5.531255 | — | — | 0.000e+00 | 0.000e+00 | — | — | 0 | 0 | 0 | 6.700 |
| L2 | 4 | 1e-08 | S0 | 8/8 | completed | 5.531255 | — | — | 0.000e+00 | 0.000e+00 | 1.198e-06 | 1.198e-06 | 0 | 0 | 244830 | 21.939 |
| L2 | 4 | 1e-08 | SP | 8/8 | completed | 5.531255 | 1.000000 | 1.000000 | 0.000e+00 | 0.000e+00 | 9.450e-08 | 9.450e-08 | 0 | 0 | 11568 | 1.975 |
| L2 | 4 | 1e-08 | I | 8/8 | completed | 5.531255 | — | — | 0.000e+00 | 0.000e+00 | 1.642e-07 | 1.642e-07 | 0 | 0 | 320976 | 98.069 |

### A1 identity decomposition (`Delta Psi_D - Delta Psi_A = sum r_t^A + sum (B_t^D - B_t^A)`)

| Base | r | cg_tol | Method | dPsi_D - dPsi_A | sum r_t^A | sum (B_t^D - B_t^A) |
|---|---:|---:|---|---:|---:|---:|
| L1 | 1 | 1e-04 | S0 | +0.000000 | 0.000000 | +0.000000 |
| L1 | 1 | 1e-04 | SP | +0.000000 | 0.000000 | +0.000000 |
| L1 | 1 | 1e-04 | I | +0.000000 | 0.000000 | +0.000000 |
| L1 | 1 | 1e-08 | S0 | +0.000000 | 0.000000 | +0.000000 |
| L1 | 1 | 1e-08 | SP | +0.000000 | 0.000000 | +0.000000 |
| L1 | 1 | 1e-08 | I | +0.000000 | 0.000000 | +0.000000 |
| L1 | 4 | 1e-04 | S0 | +0.000000 | 0.000000 | +0.000000 |
| L1 | 4 | 1e-04 | SP | +0.000000 | 0.000000 | +0.000000 |
| L1 | 4 | 1e-04 | I | +0.000000 | 0.000000 | +0.000000 |
| L1 | 4 | 1e-08 | S0 | +0.000000 | 0.000000 | +0.000000 |
| L1 | 4 | 1e-08 | SP | +0.000000 | 0.000000 | +0.000000 |
| L1 | 4 | 1e-08 | I | +0.000000 | 0.000000 | +0.000000 |
| L2 | 1 | 1e-04 | S0 | +2.818733 | 0.396884 | +2.421849 |
| L2 | 1 | 1e-04 | SP | +0.000000 | 0.000000 | +0.000000 |
| L2 | 1 | 1e-04 | I | +0.000000 | 0.000000 | +0.000000 |
| L2 | 1 | 1e-08 | S0 | +0.000000 | 0.000000 | +0.000000 |
| L2 | 1 | 1e-08 | SP | +0.000000 | 0.000000 | +0.000000 |
| L2 | 1 | 1e-08 | I | +0.000000 | 0.000000 | +0.000000 |
| L2 | 4 | 1e-04 | S0 | +5.531255 | 0.585685 | +4.945570 |
| L2 | 4 | 1e-04 | SP | +0.291938 | 0.042527 | +0.249411 |
| L2 | 4 | 1e-04 | I | +0.000000 | 0.000000 | +0.000000 |
| L2 | 4 | 1e-08 | S0 | +0.000000 | 0.000000 | +0.000000 |
| L2 | 4 | 1e-08 | SP | +0.000000 | 0.000000 | +0.000000 |
| L2 | 4 | 1e-08 | I | +0.000000 | 0.000000 | +0.000000 |

## Tier 2 — T = 20 on L2 (`cg_tol = 1e-8`)

| Base | r | Method | Acc/Steps | Stop reason | dPsi_final | SP/D | Regret max | Regret sum | Bound max (all) | Unres | False imp | Matvecs | Wall (s) |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L2 | 1 | D | 20/20 | completed | 6.140648 | — | 0.000e+00 | 0.000e+00 | — | 0 | 0 | 0 | 16.166 |
| L2 | 1 | SP | 20/20 | completed | 6.140648 | 1.000000 | 0.000e+00 | 0.000e+00 | 5.926e-08 | 0 | 0 | 11244 | 3.354 |
| L2 | 4 | D | 20/20 | completed | 11.191381 | — | 0.000e+00 | 0.000e+00 | — | 0 | 0 | 0 | 16.737 |
| L2 | 4 | SP | 20/20 | completed | 11.191381 | 1.000000 | 0.000e+00 | 0.000e+00 | 3.466e-07 | 0 | 0 | 29028 | 5.084 |

## Oracles (O1–O4)
- **O1 (`PASS` — all-candidate choice bound):** On every step with finite `C_t`, `regret_t <= C_t + 1e-9` holds with `0` violations. `SP` has `0` unresolved steps (`C_t` finite on every step) across all `L1` and `L2` cells (`T = 8` and `T = 20`). `S0` has `1` unresolved step (`no_certified_improvement`, 0/49 certified, stopped at `t = 0`) on `L2, r = 1, cg_tol = 1e-4` and `L2, r = 4, cg_tol = 1e-4`.
- **O2 (`PASS` — #2607 reproduction):** Same host as `#2607` (`Windows-11-10.0.26300-SP0`, `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, PyTorch `2.15.0+cpu`); all `24/24` `(base, r, cg_tol, method)` runs at `T = 8` match `#2607` `accepted_seq` and `matvecs` identically (`0` diffs).
- **O3 (`PASS` — A1 telescope):** Across all `T = 8` and `T = 20` cells and all methods, `max |Delta Psi_final - sum_t a_t| = 7.090e-10 <= 1e-9`.
- **O4 (`PASS` — A1 rational witness):** Exact `Fraction` evaluation on `A = [2, 10, 101, 5]` gives `D` ratio `5`, conservative `A` ratio `101/2`, regret ratio `2`, and old-O3 shortfall `log(101/20) = 1.6193882432872684 > 0`.

## PROVED / OBSERVED / CONDITIONAL
- **PROVED:** The exact rational witness O4 establishes that `Delta Psi_D >= Delta Psi_A - sum r_t^A` is not an identity across diverging sampled neighbourhoods (`log(101/20) > 0`); the exact relation is `Delta Psi_D - Delta Psi_A = sum r_t^A + sum (B_t^D - B_t^A)`. The all-candidate bound `C_t` is sound whenever every candidate in the sampled neighbourhood is certified (`O1 PASS`).
- **OBSERVED:**
  - At `cg_tol = 1e-8`, `SP` matches `I` (`T = 8`) and `D` (`T = 8` and `T = 20`) identically (`SP/I = 1.000000`, `SP/D = 1.000000`, `regret_sum = 0.000e+00`, `0` false improvements, `0` unresolved steps) on every `L1` and `L2` cell.
  - At `cg_tol = 1e-4`, `SP` matches `I` and `D` on `L1` (`r = 1, 4`) and `L2, r = 1`, but on `L2, r = 4` (`T = 8`) `SP` attains `Delta Psi_final = 5.239317` vs `I = D = 5.531255` (`SP/I = 0.947220 < 0.99`, `SP/D = 0.947220 < 0.95`), driven by a loose-tolerance trajectory split (`regret_sum = 4.253e-02`, `sum(B_t^D - B_t^A) = +0.249411`).
- **CONDITIONAL:** Measured speedups and quality ratios are conditional on the frozen bases `L1`/`L2`, exact-rank Nyström preconditioning (`precond_rank = 200`), and the stated sampled-neighbourhood baseline; no local- or global-optimum claim is made from sampled neighbourhoods.

## Decision and next question
- **Decision:** **`SEARCH-QUALITY-LOOSE`** — O1–O4 PASS, `SP` has `0` false improvements and `0` unresolved steps on every cell, and every ratio bar (`SP/I >= 0.99`, `SP/D >= 0.95`) passes at `cg_tol = 1e-8` (`T = 8` and `T = 20`, all ratios `1.000000`), failing only at `cg_tol = 1e-4` (`L2, r = 4`). This establishes the tolerance rule **`cg_tol <= 1e-8`** for certified batch swap search.
- **Next question unlocked:** Architect-owned scoped `src/` specification for `sensor_swap_search` built on `sensor_swap_bounds_batch` (§348 + exact-rank Nyström) with the documented `cg_tol <= 1e-8` tolerance rule.
