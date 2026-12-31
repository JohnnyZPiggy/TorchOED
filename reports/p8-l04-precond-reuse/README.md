# P8 / L04: Reuse of One Nyström Preconditioner Along the Frank–Wolfe Path on S3 (#2586)

## Question
`sensor_gap_bound(precond_rank=ℓ)` (#2580) builds a fresh Nyström preconditioner of `N(w)` at every call. Along a Frank–Wolfe path the weights `w_t` change. Does a single preconditioner built **once** at the first iterate `w₀` (`tol = 1e-1`) keep its iteration gain at later iterates (`tol ∈ {1e-2, 1e-3, 1e-4, 1e-6}`) so a solver can cache it?

## Inputs
- **Instance:** S3 (`n = 200`, `m = 300`, `k = 10`, `σ = 1e-2`, seed `4042`), identical to #2553/#2565.
- **Iterates:** `w_t = sensor_placement(K, k=10, sigma=1e-2, tol=tol)['weights']` for `tol ∈ {1e-1, 1e-2, 1e-3, 1e-4, 1e-6}` (`ITER_TOLS` from `reports/p8-l04-gap-safe-screening/probe.py`).
- **Path movement:** maximum relative change `max_t ‖w_t − w₀‖₁ / ‖w₀‖₁ = 3.149817e-04` (`0.0315%`) along the five-iterate path.
- **Preconditioner:** `build_nystrom` and `apply_pinv` imported via `importlib` from `reports/p8-l04-nystrom-relaxed/probe.py` with `ℓ = 80`, sketch seed `7080`.
- **Measured code:** `reports/p8-l04-precond-reuse/probe.py` at git SHA `4f0df7c729a3802dd5fe4f992167d37f8723c7b8`.
- **Host & runtime:** `Windows-11-10.0.26300-SP0` / `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, torch `2.15.0+cpu`; wall `39.6322` s, summed CPU `313.9219` s.

## Method
At every iterate `w_t` and every `cg_tol ∈ {1e-4, 1e-6, 1e-8}`, ran block PCG on `A(w_t) X = U` with unpreconditioned stopping `‖r_i‖ ≤ cg_tol ‖u_i‖` (cap `1000`) in three variants: `(0)` unpreconditioned, `(F)` fresh `ℓ = 80` Nyström preconditioner at `w_t`, and `(R)` reused `ℓ = 80` Nyström preconditioner built once at `w₀` (`tol = 1e-1`). Total column-matvecs = `Σ col_iters + m` (explicit residual) `+ ℓ` for `(F)` at every iterate and for `(R)` only at `w₀`. Recorded certified §198(d) `Ḡ`, preconditioned condition number `κ(P⁻¹ᐟ² A(w_t) P⁻¹ᐟ²)`, and the A1 certified spectral-drift bound `β/α` from `S = Ḡ_R(w₀) + Ḡ_R(w_t)` with `α = max(0, 1 − √(2S))` and `β = 1 + S + √(S² + 2S)`.

## Results

### Condition Number Drift Along the Frank–Wolfe Path

| `tol` | Exact gap | `‖w_t − w₀‖₁ / ‖w₀‖₁` | `κ(A(w_t))` `(0)` | `κ(P_F⁻¹ᐟ² A P_F⁻¹ᐟ²)` `(F)` | `κ(P_R⁻¹ᐟ² A P_R⁻¹ᐟ²)` `(R)` | `κ_R(w_t) / κ_R(w₀)` |
|---:|---:|---:|---:|---:|---:|---:|
| `1e-01` | `9.640e-02` | `0.000e+00` | `117710.9` | `879.78` | `879.78` | `1.000000` |
| `1e-02` | `9.940e-03` | `2.788e-04` | `117714.5` | `879.71` | `879.75` | `0.999964` |
| `1e-03` | `9.894e-04` | `3.140e-04` | `117714.4` | `879.71` | `879.74` | `0.999960` |
| `1e-04` | `9.846e-05` | `3.149e-04` | `117714.5` | `879.71` | `879.74` | `0.999960` |
| `1e-06` | `9.790e-07` | `3.150e-04` | `117714.5` | `879.71` | `879.74` | `0.999960` |

### Column-Matvecs and Certified Gaps

| `tol` | `cg_tol` | Lib `cg_it` | `(0)` max it | `(0)` total mv | `(F)` total mv | `(R)` total mv | `R / F` | `R / 0` | `Ḡ (0)` | `Ḡ (F)` | `Ḡ (R)` | Meets bar |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `1e-01` | `1e-04` | 472 | 472 | 128470 | 19333 | 19333 | `1.0000` | `0.1505` | `1.094e-01` | `1.093e-01` | `1.093e-01` | yes |
| `1e-01` | `1e-06` | 726 | 726 | 205414 | 31070 | 31070 | `1.0000` | `0.1513` | `9.640e-02` | `9.640e-02` | `9.640e-02` | yes |
| `1e-01` | `1e-08` | 949 | 949 | 273421 | 40727 | 40727 | `1.0000` | `0.1490` | `9.640e-02` | `9.640e-02` | `9.640e-02` | yes |
| `1e-02` | `1e-04` | 475 | 475 | 128284 | 19351 | 19278 | `0.9962` | `0.1503` | `2.492e-02` | `2.556e-02` | `2.551e-02` | yes |
| `1e-02` | `1e-06` | 725 | 725 | 205108 | 31060 | 30968 | `0.9970` | `0.1510` | `9.942e-03` | `9.941e-03` | `9.941e-03` | yes |
| `1e-02` | `1e-08` | 954 | 954 | 273892 | 40756 | 40678 | `0.9981` | `0.1485` | `9.940e-03` | `9.940e-03` | `9.940e-03` | yes |
| `1e-03` | `1e-04` | 466 | 466 | 128500 | 19343 | 19242 | `0.9948` | `0.1497` | `2.235e-02` | `2.297e-02` | `2.085e-02` | yes |
| `1e-03` | `1e-06` | 726 | 726 | 205342 | 31048 | 30970 | `0.9975` | `0.1508` | `9.906e-04` | `9.907e-04` | `9.904e-04` | yes |
| `1e-03` | `1e-08` | 951 | 951 | 273524 | 40748 | 40702 | `0.9989` | `0.1488` | `9.894e-04` | `9.894e-04` | `9.894e-04` | yes |
| `1e-04` | `1e-04` | 473 | 473 | 128719 | 19334 | 19279 | `0.9972` | `0.1498` | `2.108e-02` | `2.211e-02` | `2.142e-02` | yes |
| `1e-04` | `1e-06` | 719 | 719 | 205506 | 31084 | 30994 | `0.9971` | `0.1508` | `9.943e-05` | `9.953e-05` | `9.948e-05` | yes |
| `1e-04` | `1e-08` | 950 | 950 | 273753 | 40765 | 40672 | `0.9977` | `0.1486` | `9.846e-05` | `9.846e-05` | `9.846e-05` | yes |
| `1e-06` | `1e-04` | 466 | 466 | 128838 | 19351 | 19259 | `0.9952` | `0.1495` | `2.098e-02` | `2.062e-02` | `2.161e-02` | yes |
| `1e-06` | `1e-06` | 725 | 725 | 205433 | 31116 | 31008 | `0.9965` | `0.1509` | `2.371e-06` | `2.372e-06` | `2.413e-06` | yes |
| `1e-06` | `1e-08` | 949 | 949 | 274039 | 40789 | 40670 | `0.9971` | `0.1484` | `9.790e-07` | `9.791e-07` | `9.791e-07` | yes |

### Certified Preconditioner Spectral Drift (Amendment A1)

This bound concerns spectral deterioration of the **reused** preconditioner `P₀` (`κ_R(w_t) / κ_R(w₀) ≤ β / α`), not PCG iteration counts or wall time.

| `tol` | `cg_tol` | `S = Ḡ_R(w₀) + Ḡ_R(w_t)` | `β / α` | Observed drift `κ_R(w_t) / κ_R(w₀)` |
|---:|---:|---:|---:|---:|
| `1e-02` | `1e-04` | `1.347963e-01` | `3.4761` | `0.999964` |
| `1e-02` | `1e-06` | `1.063386e-01` | `2.9316` | `0.999964` |
| `1e-02` | `1e-08` | `1.063364e-01` | `2.9315` | `0.999964` |
| `1e-03` | `1e-04` | `1.301382e-01` | `3.3821` | `0.999960` |
| `1e-03` | `1e-06` | `9.738768e-02` | `2.7733` | `0.999960` |
| `1e-03` | `1e-08` | `9.738548e-02` | `2.7732` | `0.999960` |
| `1e-04` | `1e-04` | `1.307115e-01` | `3.3936` | `0.999960` |
| `1e-04` | `1e-06` | `9.649679e-02` | `2.7578` | `0.999960` |
| `1e-04` | `1e-08` | `9.649451e-02` | `2.7578` | `0.999960` |
| `1e-06` | `1e-04` | `1.309057e-01` | `3.3975` | `0.999960` |
| `1e-06` | `1e-06` | `9.639972e-02` | `2.7561` | `0.999960` |
| `1e-06` | `1e-08` | `9.639703e-02` | `2.7561` | `0.999960` |

## Oracles
- **O1 (library match):** **PASS** — `(0)` max iteration count equals `sensor_gap_bound(..., precond_rank=0)['cg_iterations']` on all 15/15 rows (`O1_fail = None`).
- **O2 (gap soundness):** **PASS** — every variant's certified `Ḡ ≥ exact_gap − 1e-10·max(1, |exact_gap|)` across all 45 runs (`O2_fail = None`).
- **O3 (certified drift bound):** **PASS** — `κ_R(w_t) / κ_R(w₀) ≤ (β / α)·(1 + 1e-8)` on all 12/12 non-vacuous later-iterate rows (`β/α ∈ [2.7561, 3.4761]` vs observed drift `[0.999960, 0.999964]`; `O3_fail = None`).

## Epistemic Status
- **PROVED:** §198(d) quadratic bounds evaluated from the explicit residual `E = U − A(w_t)X` certify a valid upper bound `Ḡ ≥ exact_gap` for any iterate `X` (regardless of preconditioner) in exact arithmetic. The Amendment A1 drift inequality `κ(P₀⁻¹ᐟ² A(w_t) P₀⁻¹ᐟ²) / κ(P₀⁻¹ᐟ² A(w₀) P₀⁻¹ᐟ²) ≤ β/α` from `S = G₀ + G_t` (for `w₀, w_t ∈ 𝒲_k` and certified FW gap bounds `G₀, G_t`) is **PROVED** in exact arithmetic (Architect-verified).
- **OBSERVED:** Across all 12 later-iterate `(tol, cg_tol)` pairs (`tol ∈ {1e-2, 1e-3, 1e-4, 1e-6}`), reusing the `w₀` preconditioner `(R)` achieves `R / F ∈ [0.9948, 0.9989]` (strictly `≤ 1.00`, saving the `ℓ = 80` rebuild cost) and `R / 0 ∈ [0.1484, 0.1510]` (`6.6–6.7×` fewer matvecs than unpreconditioned `(0)`). Along the path `max ‖w_t − w₀‖₁ / ‖w₀‖₁ = 3.150e-04`, and `κ_R` remains `879.78` → `879.74` (observed drift `0.999960`–`0.999964`), virtually indistinguishable from fresh `κ_F` (`879.71`).
- **CONDITIONAL:** Both §198(d) gap certification and the float64 evaluation of the A1 drift bound use IEEE-754 `float64` arithmetic without outward rounding.

## Decision
**REUSE-GO** — at every later iterate and every `cg_tol`, `R / F ≤ 0.9989 ≤ 1.25` and `R / 0 ≤ 0.1510 ≤ 0.50`, with O1–O3 PASS (O3 does not enter the REUSE decision).

## Next Question Unlocked
Per the pre-registered rule (`REUSE-GO`): specify a `src/` option to pass or return a cached Nyström preconditioner in `sensor_gap_bound`.
