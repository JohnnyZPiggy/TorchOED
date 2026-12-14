# P15 W91 — Reproducible D–A Pareto Fronts and Integer Dominance Oracle (§257)

- **Environment:** CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, PyTorch `2.15.0+cpu`, base SHA `b39afa2745f7b9548693cc910982bdc779050003`
- **Command:** `python examples/p15_pareto_front.py --out reports/p15-front`
- **Wall time:** `4.96 s`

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

## 2. Industrial case (2-factor quadratic on 3×3 grid)

| Point | Kind | λ_D / ε | e_D | e_A | gap | μ |
|---:|---|---:|---:|---:|---:|---:|
| 0 | weighted | λ=0.00 | 0.92284621 | 1.00000000 | 4.66e-13 | ∞ |
| 5 | weighted | λ=0.25 | 0.94258282 | 0.99675405 | 6.80e-13 | 3 |
| 10 | weighted | λ=0.50 | 0.96454562 | 0.98250996 | 7.94e-13 | 1 |
| 15 | weighted | λ=0.75 | 0.98670731 | 0.94415212 | 7.55e-13 | 0.3333 |
| 20 | weighted | λ=1.00 | 1.00000000 | 0.84536801 | 9.11e-13 | 0 |
| 25 | epsilon | ε=0.9136 | 0.99455618 | 0.91364889 | 1.05e-12 | 0.1682 |
| 30 | epsilon | ε=0.9990 | 0.93412515 | 0.99900000 | 1.46e-12 | 5.816 |

Across 21 weighted points (max gap `9.65e-13`) and 10 ε-constraint points (max gap `1.71e-12`), the pairwise dominance check finds max violation `0.00e+00` (PASS, ≤ `1e-8`).

## 3. Exhaustive integer oracle (n = 9 on 3×3 grid)

- Enumerated `24310` multisets (`C(17, 9)`), `5337` nonsingular, `1` integer-Pareto designs.
- Integer designs dominating any approximate front point beyond `1e-9`: `0` (PASS).
- Max Euclidean distance from integer-Pareto designs to the approximate front in ℓ-space: `0.017079`.

The exhaustive 9-run enumeration confirms that no exact integer design dominates any point on the approximate D–A front beyond `1e-9`, with a maximum ℓ-space distance of `0.017079` from the integer Pareto set to the approximate front.

## 4. Scope note

The robust multi-objective variant is out of scope for W91 and requires a §257 extension.
