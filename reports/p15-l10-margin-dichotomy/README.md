# P15 / L10: §349 Safeguarded Weight Dichotomy Margin-Informativeness on 77 F2/F4 Fronts (#2582)

## Question
Gate §349 ([Math] #2556) guarantees `δ_ext ≤ min(L, 8Ls/γ̲)` for a safeguarded weight dichotomy with slack-`s` returns, given a known exposure margin `γ̲`. On our 77 open F2/F4 instances, how large is the true oracle margin `γ̲` relative to `L`, at which slack `s` does the bound become non-trivial (`s < γ̲/8`), and how does the dichotomy's query count `Q_D` compare with the exact-oracle certified `sandwich_front_bound` count `Q_S^cert` of #2564?

## Inputs
- **Instances:** the same `77` open F2/F4 instances as #2564 (`F2` seeds `7100 + i`, `n ∈ {4, 6}`; `F4` seeds `7200 + i`, `n ∈ {5, 7}`), enumerated via `enum_nrun` (`reports/p15-l10-local-exchange/probe.py`) and extreme vertices via `extreme_envelope` (`reports/p15-l10-sandwich-weights/probe.py`), translated to `[0, L]²`.
- **Oracle margin `γ̲`:** true minimum interior extreme-vertex exposure margin (**oracle margin, not available in practice**). Instances with no interior extreme vertex (`m ≤ 2`) have `γ̲ = +∞` (two lexicographic queries suffice).
- **Baseline:** `Q_S^cert(τ)` from `reports/p15-l10-certified-sandwich/results.json` (#2564, which used **exact** returns; this comparison is exact-oracle sandwich vs slack-`s` dichotomy).
- **Gate commit:** §349 appended byte-identically to `docs/P15_GATE.md` (block SHA-256 `3722210763d1365fc3320b86bd02faffceb0c384df35a2e9f7dfff011bd9cf23`, whole-file SHA-256 `26bc45e3daeb892dfc0ac2f329cdbbaaeb89fb21cdb47250c7b07d63b8d807f9`).
- **Measured code:** `reports/p15-l10-margin-dichotomy/probe.py` at git SHA `7ff770f8282db74789bd59edcc1b119777a621dc`.
- **Host & runtime:** `Windows-11-10.0.26300-SP0` / `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, torch `2.15.0+cpu`; wall `2.7298` s, summed CPU `20.6719` s.

## Math Used
- Gate §349(b): exact lexicographic returns at `λ ∈ {0, 1}`; for each dyadic `[a, b]`, query `t = (a + b)/2` and close iff `max(U(a) − l_t(a), U(b) − l_t(b)) ≤ 4s`; query cap `3 + 2(m − 1)·max(0, ⌈log₂(L/s)⌉)`.
- Gate §349(c): `δ_ext ≤ B := min(L, 8Ls/γ̲)`, non-trivial iff `s < γ̲/8`.

## Method
Imported `enum_nrun`, `nondominated_front` from `reports/p15-l10-local-exchange/probe.py` and `extreme_envelope` from `reports/p15-l10-sandwich-weights/probe.py` via `importlib` without copying. For `s ∈ {1e-3, 1e-4, 1e-6}`, ran §349(b) with exact lexicographic returns at `λ = 0, 1` and an adversarial oracle elsewhere (among image points with `λx₁ + (1−λ)x₂ ≥ h(λ) − s`, returns the point maximising directed `L∞` distance `min_{z∈E} max(0, z₁ − x₁, z₂ − x₂)`, ties by lowest index, with `u = v + s`). Also ran `s = 0` with exact maximisers (#2564 tie rule) and depth cap `40`.

## Results

### Combined (77 open instances)
- Finite `γ̲`: `39/77` (`γ̲ = +∞`, no interior extreme vertex: `38/77`); median `γ̲/L` (finite): `1.0885e-03`.
- Smallest `s` where `≥ 50%` of all 77 instances are non-trivial (`s < γ̲/8`): `s < 7.6385e-03` (already `75.3%` at `s = 1e-3` and `100.0%` at `s = 1e-4`).
- Exact `s = 0` (depth cap 40): median `Q_D = 129`, median `δ_ext = 0.000e+00`.

| `s` | Non-trivial (`s < γ̲/8`) | Median `B` | Median `δ_ext` | Max `δ_ext/B` | Median `Q_D` | Median cap | Median `Q_S^cert` (#2564, exact) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1e-03` | `58/77` (`75.3%`) | `7.4059e-01` | `0.000e+00` | `1.8835e-03` | `11` | `51` | `3` |
| `1e-04` | `77/77` (`100.0%`) | `7.4059e-02` | `0.000e+00` | `0.0000e+00` | `21` | `67` | `4` |
| `1e-06` | `77/77` (`100.0%`) | `7.4059e-04` | `0.000e+00` | `0.0000e+00` | `39` | `91` | `5` |

### Per-Family Summary

| Family | `N` (fin / `∞`) | Med `γ̲/L` (fin) | `s` | Non-trivial | Med `B` | Med `δ_ext` | Max `δ_ext/B` | Med `Q_D` | Med cap | Med `Q_S^cert` |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F2_n4 | `12` (`4/8`) | `5.2725e-04` | `1e-03` | `9/12` (`75.0%`) | `0.0000e+00` | `0.000e+00` | `0.0000e+00` | `11.0` | `29.0` | `3.0` |
| F2_n4 | `12` (`4/8`) | `5.2725e-04` | `1e-04` | `12/12` (`100.0%`) | `0.0000e+00` | `0.000e+00` | `0.0000e+00` | `20.0` | `37.0` | `3.0` |
| F2_n4 | `12` (`4/8`) | `5.2725e-04` | `1e-06` | `12/12` (`100.0%`) | `0.0000e+00` | `0.000e+00` | `0.0000e+00` | `33.0` | `49.0` | `3.0` |
| F2_n6 | `23` (`14/9`) | `1.1063e-03` | `1e-03` | `17/23` (`73.9%`) | `2.0252e+00` | `0.000e+00` | `0.0000e+00` | `13` | `55` | `5` |
| F2_n6 | `23` (`14/9`) | `1.1063e-03` | `1e-04` | `23/23` (`100.0%`) | `2.0252e-01` | `0.000e+00` | `0.0000e+00` | `27` | `67` | `5` |
| F2_n6 | `23` (`14/9`) | `1.1063e-03` | `1e-06` | `23/23` (`100.0%`) | `2.0252e-03` | `0.000e+00` | `0.0000e+00` | `51` | `95` | `5` |
| F4_n5 | `21` (`9/12`) | `2.4657e-03` | `1e-03` | `17/21` (`81.0%`) | `0.0000e+00` | `0.000e+00` | `0.0000e+00` | `11` | `31` | `3` |
| F4_n5 | `21` (`9/12`) | `2.4657e-03` | `1e-04` | `21/21` (`100.0%`) | `0.0000e+00` | `0.000e+00` | `0.0000e+00` | `17` | `37` | `3` |
| F4_n5 | `21` (`9/12`) | `2.4657e-03` | `1e-06` | `21/21` (`100.0%`) | `0.0000e+00` | `0.000e+00` | `0.0000e+00` | `33` | `51` | `3` |
| F4_n7 | `21` (`12/9`) | `1.0325e-03` | `1e-03` | `15/21` (`71.4%`) | `1.2568e+00` | `0.000e+00` | `1.8835e-03` | `11` | `55` | `5` |
| F4_n7 | `21` (`12/9`) | `1.0325e-03` | `1e-04` | `21/21` (`100.0%`) | `1.2568e-01` | `0.000e+00` | `0.0000e+00` | `21` | `67` | `5` |
| F4_n7 | `21` (`12/9`) | `1.0325e-03` | `1e-06` | `21/21` (`100.0%`) | `1.2568e-03` | `0.000e+00` | `0.0000e+00` | `47` | `95` | `5` |

## Oracles
- **O1 (soundness):** **PASS** — `δ_ext ≤ B + 1e-12` on every `(instance, s)` with finite `γ̲` (`O1_fail = None`).
- **O2 (query cap):** **PASS** — `Q_D ≤ 3 + 2(m − 1)·max(0, ⌈log₂(L/s)⌉)` on every run with `s > 0` (`O2_fail = None`).
- **O3 (exact §349(e) example):** **PASS** — `λ_B = 6/11`, `γ(B) = 1/440`, `D = 14`, `cap = 59`, `bound = 264/625` at `s = 1/10000`; exact dichotomy run on `{A, B, C}` gives `δ_ext = 0.0` (`Q = 143`).

## Epistemic Status
- **PROVED:** §349(b)–(c) query cap and coverage guarantee `δ_ext ≤ min(L, 8Ls/γ̲)` in exact arithmetic given a valid lower bound `γ̲ ≤ min_z γ(z)`.
- **OBSERVED:** On the 77 open F2/F4 fronts, `38/77` have no interior extreme vertex (`γ̲ = +∞`), and among the `39/77` with finite `γ̲`, median `γ̲/L = 1.0885e-03`. Although `100.0%` (`77/77`) are non-trivial (`s < γ̲/8`) at `s = 1e-4` (and `≥ 50%` already at `s < 7.6385e-03`), the median bound `B` at `s = 1e-4` is `7.4059e-02 > 1e-2` (reaching `7.4059e-04` only at `s = 1e-6`, where median `Q_D = 39` vs exact-oracle `Q_S^cert = 5`). Realised `δ_ext` is `0.0` at the median for all tested slacks.
- **CONDITIONAL:** `ℓ_1 = p⁻¹ log det M` and `ℓ_2 = −log tr M⁻¹` are computed in IEEE-754 `float64` without outward rounding; `γ̲` here is the true oracle margin and is not available as a practical input.

## Decision
**MARGIN-VACUOUS** — at `s = 1e-4`, `77/77` (`100.0%` ≥ 50%) are non-trivial, but median `B = 7.4059e-02 > 1e-2` (O1–O3 PASS; `≥ 50%` become non-trivial at `s < 7.6385e-03`).

## Next Question Unlocked
Per the pre-registered rule (`MARGIN-VACUOUS`): margins are too small on these finite-run fronts for the `8Ls/γ̲` bound to hit `≤ 1e-2` at `s = 1e-4`; the exact-oracle sandwich (#2564) remains the practical certificate and the margin route is closed for this regime.
