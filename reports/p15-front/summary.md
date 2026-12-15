# P15 W91 — Adaptive D–A Pareto Front, Integer Dominance Oracle, and Cost–Information Front (§257, §260, §262)

- **Environment:** CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, PyTorch `2.15.0+cpu`, base SHA `0a8e847a27d0c3fc1a514259786cfc881aba2f6e`
- **Command:** `python examples/p15_pareto_front.py --out reports/p15-front`
- **Wall time (D–A + integer oracle):** `4.73 s`

## 1. Analytic case (§257 (d): quadratic on {-1, 0, 1})

| Point | λ_D / ε | w_end | e_D | e_A | gap | μ |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | λ=0.00 | 0.25000000 | 0.94494079 | 1.00000000 | 0.00e+00 | ∞ |
| 3 | λ=0.15 | 0.25675676 | 0.95314601 | 0.99926954 | 2.95e-13 | 5.667 |
| 7 | λ=0.35 | 0.26767677 | 0.96509319 | 0.99500051 | 4.15e-13 | 1.857 |
| 10 | λ=0.50 | 0.27777778 | 0.97467258 | 0.98765432 | 3.80e-13 | 1 |
| 13 | λ=0.65 | 0.29012346 | 0.98440645 | 0.97424173 | 5.79e-13 | 0.5385 |
| 17 | λ=0.85 | 0.31159420 | 0.99591495 | 0.93929847 | 9.76e-13 | 0.1765 |
| 20 | λ=1.00 | 0.33333333 | 1.00000000 | 0.88888889 | 0.00e+00 | 0 |

Every weighted point satisfies `w ∈ [1/4, 1/3]` within `1e-8`, `λ_D = 0.5` gives `w = 0.277777777778` (error `5.63e-14` vs `5/18`), and the maximum §257 (b) gap is `9.97e-13`.

## 2. Industrial case — adaptive D–A front to δ ≤ 1e-3 (§260 (a))

| Point | Kind | λ_D / ε | e_D | e_A | gap | μ |
|---:|---|---:|---:|---:|---:|---:|
| 0 | weighted | λ=0.00 | 0.92284621 | 1.00000000 | 3.95e-11 | ∞ |
| 5 | weighted | λ=0.55 | 0.96950093 | 0.97689908 | 9.94e-11 | 0.8033 |
| 10 | weighted | λ=1.00 | 1.00000000 | 0.84536801 | 9.26e-11 | 0 |
| 11 | epsilon | ε=0.8454 | 1.00000000 | 0.84536801 | 9.11e-13 | 0 |
| 20 | epsilon | ε=0.9990 | 0.93412515 | 0.99900000 | 1.46e-12 | 5.816 |

Adaptive §260 (a) insertion reaches `δ = 9.858e-04 <= 1e-3` in `11` λ values (max weighted gap `9.94e-11`, 10 ε-constraint points max gap `1.85e-12`), and the pairwise dominance check finds max violation `0.00e+00` (PASS, ≤ `1e-8`).

## 3. Exhaustive integer oracle (n = 9 on 3×3 grid)

- Enumerated `24310` multisets (`C(17, 9)`), `5337` nonsingular, `1` integer-Pareto designs.
- Integer designs dominating any approximate front point beyond `1e-9`: `0` (PASS).
- Max Euclidean distance from integer-Pareto designs to the approximate front in ℓ-space: `0.017168`.

## 4. Adaptive cost–information front (§260 (b), §262 (c))

- **Environment:** CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, PyTorch `2.15.0+cpu`, base SHA `0a8e847a27d0c3fc1a514259786cfc881aba2f6e`
- **Command:** `python examples/p15_cost_tradeoff.py`
- **Wall time:** `0.50 s` · `B_D = 1.666667` · interval `[1.05, 1.666667]` · budgets `18` · final gap `8.4391e-03` (τ = `0.01`, hit cap: `False`)

| Budget B | ℓ_D | Cost | ν | Certificate G |
|---:|---:|---:|---:|---:|
| 1.050000 | -2.01425629 | 1.050000 | 13.026873 | 2.22e-03 |
| 1.059635 | -1.90016884 | 1.059635 | 10.855519 | 1.85e-03 |
| 1.069271 | -1.80375150 | 1.069271 | 9.287233 | 1.48e-03 |
| 1.078906 | -1.72039438 | 1.078906 | 8.086956 | 0.00e+00 |
| 1.088542 | -1.64709115 | 1.088542 | 7.163697 | 0.00e+00 |
| 1.107812 | -1.52293410 | 1.107812 | 5.809961 | 0.00e+00 |
| 1.127083 | -1.42216896 | 1.127083 | 4.881645 | 2.47e-03 |
| 1.146354 | -1.33549933 | 1.146354 | 4.176639 | 2.03e-03 |
| 1.165625 | -1.26066268 | 1.165625 | 3.633785 | 1.67e-03 |
| 1.204167 | -1.13533425 | 1.204167 | 2.846458 | 0.00e+00 |
| 1.242708 | -1.03659882 | 1.242708 | 2.306616 | 8.88e-16 |
| 1.281250 | -0.95575478 | 1.281250 | 1.906602 | 0.00e+00 |
| 1.319792 | -0.88850908 | 1.319792 | 1.594645 | 0.00e+00 |
| 1.358333 | -0.83208986 | 1.358333 | 1.340985 | 0.00e+00 |
| 1.435417 | -0.74485700 | 1.435417 | 0.940695 | 0.00e+00 |
| 1.512500 | -0.68512471 | 1.512500 | 0.617052 | 8.88e-16 |
| 1.589583 | -0.64908693 | 1.589583 | 0.318559 | 0.00e+00 |
| 1.666667 | -0.63651417 | 1.666667 | 0.000000 | 1.85e-16 |

Adaptive bisection certifies the cost–information front to `gap = 8.4391e-03 <= 0.01` in `18` budgets, and the returned values satisfy monotonicity and concavity within the certificates.

## 5. Scope note

The robust multi-objective variant is out of scope for W91 and requires a §257 extension.
