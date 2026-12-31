# P8 / L04 — Nyström preconditioning of the §198(d) certified gap at dense relaxed S3 (#2554)

## Question
Does one randomized Nyström preconditioner of `N(w) = σ⁻² U diag(w) Uᵀ`, with rank `ℓ ≪ n`, cut the column-matvecs (setup and final explicit residual included) needed for the §198(d) certified gap at the dense relaxed S3 iterate by `≥ 2×`, and does the benefit track `d_eff(1) = tr(N(N + I)⁻¹)`?

## Inputs (frozen, float64, CPU)
- **Git SHA (committed measured `probe.py`):** `87a2dd5c8ebb72897bdaa3b188416fae355569f2`
- **Host:** `Windows-11-10.0.26300-SP0` · CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD` · Python `3.14.6` · PyTorch `2.15.0+cpu`
- **Runtime:** wall `32.8765 s`, summed CPU `259.9375 s`
- **Seeds:** S2 `4041`, S3 `4042`, Nyström sketch `Ω` `7000 + ell`
- **S3 (decision case):** `n = 200`, `m = 300`, `k = 10`, `σ = 0.01`, `nnz(w) = 300/300`, exact dense `G(w) = 0.000989426131`, `d_eff(1) = 155.1046`, `κ(B) = 117714.38`, `ℓ ∈ {0, 10, 20, 40, 80}`.
- **S2 (small reference, excluded from decision):** `n = 8`, `m = 12`, `k = 3`, `σ = 0.707107`, `nnz(w) = 9/12`, exact dense `G(w) = 0.000926275733`, `d_eff(1) = 5.3971`, `κ(B) = 19.41`, `ℓ ∈ {0, 2, 4}`.
- Inputs use host-specific `torch.randn` (frozen-input rule in #83); all ratios compare against the same-host `ℓ = 0` baseline.

## Math used
- **§198(d) (`docs/P8_GATE.md`):** residual and quadratic gradient intervals (`bounds_from_x`, imported from `reports/p8-l04-adaptive-gap/probe.py`) depend only on the iterate `X` and the **explicit unpreconditioned** residual `R = U − B X`, so they remain valid for any PCG iterate (never using the preconditioned residual).
- **Randomized Nyström preconditioner:** Frangella, Tropp & Udell (2023, *SIAM J. Matrix Anal. Appl.* 44, Alg. 2.1 and eq. (5.3), `μ = 1`) applied to `N(w)` with orthonormal Gaussian sketch `Ω` (seed `7000 + ℓ`), setup cost `ℓ` column-matvecs of `N(w)`.
- **Exact-arithmetic interpretation note (A1):** when `N̂ = N₀` has exact rank `k < n`, `P⁻¹` equals `(1 + λ_k)(I + N₀)⁻¹` on `range(N₀)` and the identity on its complement, leaving at most two base preconditioned eigenvalues `{1, 1 + λ_k}` (and at most `r + 2` after a rank-`r` downdate confined to `range(N₀)`), which explains the exact-rank gain of #2552; no iteration cap is asserted for the shifted float64 sketch here.

## Method
For each `(case, ℓ)`, build `P` once; for each tolerance `t ∈ {1e-1, …, 1e-10}` run block PCG on `B X = U` (all `m` columns, cap `1,000` iterations/column, unpreconditioned stop `‖r_i‖ ≤ t ‖u_i‖`), count total column-matvecs `Σ col_iters + ℓ + m` (setup + final explicit residual `B X`), and evaluate `Ḡ_int` via `bounds_from_x`. The denominator for all ratios is the **same-host `ℓ = 0` total including the final `m`-column residual** (A1); predecessor CG-only counts (`167,705` and `241,374`) are quoted only as a cross-reference.

## Results — S3 (decision case)

| ℓ | ℓ / d_eff(1) | λ_min(P⁻¹) | κ(P⁻¹/² B P⁻¹/²) | Ḡ ≤ 1e-2 (total) | vs ℓ=0 | excess ≤ 1e-4 (total) | vs ℓ=0 | excess ≤ 1e-6 (total) | vs ℓ=0 | Precond wall (s) | Precond CPU (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.0000 | 1.000000e+00 | 117714.38 | 168,005 | 1.000× (1.00×) | 205,342 | 1.000× (1.00×) | 241,674 | 1.000× (1.00×) | 0.0663 | 0.1875 |
| 10 | 0.0645 | 2.444587e-01 | 83688.14 | 148,672 | 0.885× (1.13×) | 181,912 | 0.886× (1.13×) | 181,912 | 0.753× (1.33×) | 1.0742 | 8.1406 |
| 20 | 0.1289 | 1.068461e-01 | 57251.22 | 126,513 | 0.753× (1.33×) | 126,513 | 0.616× (1.62×) | 155,158 | 0.642× (1.56×) | 0.9839 | 7.7031 |
| 40 | 0.2579 | 1.788539e-02 | 13580.61 | 76,679 | 0.456× (2.19×) | 90,765 | 0.442× (2.26×) | 108,140 | 0.447× (2.23×) | 0.6835 | 5.6562 |
| 80 | 0.5158 | 9.607886e-04 | 879.71 | 25,153 | 0.150× (6.68×) | 31,048 | 0.151× (6.61×) | 36,101 | 0.149× (6.69×) | 0.2937 | 2.1719 |

## Results — S2 (small reference, not in decision)

| ℓ | ℓ / d_eff(1) | λ_min(P⁻¹) | κ(P⁻¹/² B P⁻¹/²) | Ḡ ≤ 1e-2 (total) | vs ℓ=0 | excess ≤ 1e-4 (total) | vs ℓ=0 | excess ≤ 1e-6 (total) | vs ℓ=0 | Precond wall (s) | Precond CPU (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.0000 | 1.000000e+00 | 19.41 | 80 | 1.000× (1.00×) | 99 | 1.000× (1.00×) | 106 | 1.000× (1.00×) | 0.0002 | 0.0000 |
| 2 | 0.3706 | 8.282825e-01 | 16.87 | 79 | 0.988× (1.01×) | 101 | 1.020× (0.98×) | 108 | 1.019× (0.98×) | 0.0028 | 0.0000 |
| 4 | 0.7411 | 2.983362e-01 | 10.93 | 79 | 0.988× (1.01×) | 93 | 0.939× (1.06×) | 105 | 0.991× (1.01×) | 0.0023 | 0.0000 |

## Per-column iteration histograms (S3)

| ℓ | Target | tol | min | p25 | median | p75 | p90 | max | top-10 ‖u_i‖ mean | bot-10 ‖u_i‖ mean |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | Ḡ ≤ 1e-2 | 1e-05 | 511 | 549.0 | 564.0 | 568.2 | 575.0 | 609 | 536.30 | 580.10 |
| 0 | excess ≤ 1e-6 | 1e-07 | 750 | 792.0 | 801.0 | 820.0 | 825.0 | 845 | 788.60 | 821.20 |
| 10 | Ḡ ≤ 1e-2 | 1e-05 | 452 | 487.0 | 497.0 | 504.0 | 508.0 | 536 | 467.40 | 514.50 |
| 10 | excess ≤ 1e-6 | 1e-06 | 571 | 600.0 | 604.0 | 611.0 | 621.0 | 648 | 598.70 | 619.20 |
| 20 | Ḡ ≤ 1e-2 | 1e-05 | 391 | 413.0 | 424.0 | 427.0 | 430.0 | 463 | 405.60 | 433.10 |
| 20 | excess ≤ 1e-6 | 1e-06 | 467 | 510.0 | 513.0 | 526.0 | 528.0 | 545 | 501.80 | 528.10 |
| 40 | Ḡ ≤ 1e-2 | 1e-05 | 236 | 251.0 | 253.0 | 260.0 | 262.0 | 269 | 245.60 | 261.00 |
| 40 | excess ≤ 1e-6 | 1e-07 | 336 | 356.0 | 358.0 | 367.0 | 370.1 | 382 | 348.30 | 366.10 |
| 80 | Ḡ ≤ 1e-2 | 1e-05 | 74 | 81.0 | 83.0 | 84.0 | 85.0 | 89 | 80.00 | 85.00 |
| 80 | excess ≤ 1e-6 | 1e-07 | 113 | 118.0 | 119.0 | 121.0 | 122.0 | 125 | 117.70 | 120.40 |

## Oracles & performance screen (A1 split)
### Correctness oracles
- **O1 (containment):** **PASS** — 0 violations across all recorded `(case, ℓ, t)` rows (both `Ḡ_int ≥ G(w) − 1e-9·max(1, |G(w)|)` and per-column gradient containment).
- **O2 (baseline reproduction):** **PASS** — S3 `ℓ = 0` CG-only counts `167,705` (`Ḡ ≤ 1e-2`) and `241,374` (`excess ≤ 1e-6`), matching predecessor Windows reference `167,705` and `241,374` exactly; same-host totals including the `300`-column final residual are `168,005` and `241,674`.
- **O3(a) (SPD validity):** **PASS** — `λ_min(P⁻¹) = 2.444587e-01 > 0` (`ℓ = 10`) and `1.788539e-02 > 0` (`ℓ = 40`).
### Pre-registered performance screen
- **O3(b) (congruence condition number):** **PASS** — `κ(B) = 117714.38` vs `κ(P⁻¹/² B P⁻¹/²) = 83688.14` (`ℓ = 10`) and `13580.61` (`ℓ = 40`), both `≤ κ(B)`.

## Claim status
- **PROVED:** §198(d) intervals from `X` and explicit unpreconditioned `R = U − B X` are valid for any PCG iterate in exact arithmetic (`docs/P8_GATE.md` §198(d)).
- **OBSERVED:** On dense relaxed S3 (`d_eff(1) = 155.10`, `κ(B) = 117714.38`), randomized Nyström preconditioning cuts total column-matvecs (setup + residual included) by `2.19×` (`Ḡ ≤ 1e-2`) and `2.23×` (`excess ≤ 1e-6`) at `ℓ = 40` (`ℓ / d_eff(1) = 0.2579`), and by `6.68×` / `6.69×` at `ℓ = 80` (`ℓ / d_eff(1) = 0.5158`), reducing `κ(P⁻¹/² B P⁻¹/²)` from `117714.38` to `13580.61` (`ℓ = 40`) and `879.71` (`ℓ = 80`).
- **CONDITIONAL:** All numerical containment checks and gap bounds are evaluated in IEEE-754 float64 without outward rounding.

## Decision
- **NYSTROM-GO** — `ℓ ∈ {40, 80}` both reach `≤ 0.5×` of the same-host `ℓ = 0` totals on both `Ḡ ≤ 1e-2` and `excess ≤ 1e-6` with O1, O2, O3(a) PASS and O3(b) screen PASS. Smallest qualifying rank: **`ℓ = 40`** (`ℓ / d_eff(1) = 0.2579`), with `ℓ = 80` (`ℓ / d_eff(1) = 0.5158`) reaching `6.68×` / `6.69×`.

## Next question
Draft a library `src` spec for `sensor_gap_bound(..., precond_rank=ℓ)` (and the same option for `sensor_swap_bounds`), using the explicit unpreconditioned residual `R = U − B X` for §198(d) bounds so certificate validity is independent of the preconditioner.
