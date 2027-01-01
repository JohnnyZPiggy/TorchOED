# L01 — Directional Differentiability of D-Optimal Designs

**Working title:** *Support-Certified Differentiation, Non-Differentiability, and One-Sided Sensitivity of Finite-Candidate D-Optimal Designs*

**Status:** complete short draft; M5 proposed, Architect decides. Evidence cutoff: `main` at `1665085a`.

## Frozen Claim / Evidence Map (D1, #2404)

| ID | Candidate claim | Gate § | Merge SHA | Gate verification line (quoted from `docs/P12_GATE.md`) | Committed test / oracle |
|---|---|---|---|---|---|
| **H1** | Computable finite-gap support & uniqueness certificate for D-optimal differentiability (full column rank $|S| \le p(p+1)/2$, positivity margin, exact arithmetic) | `docs/P12_GATE.md` §248(c),(e) | `9a33eff` (PR #1731) | `ARCHITECT VERIFICATION: PASS for (a)–(c) ([Math] #1708 Q1, Q2(b) example, Q3, Q4).` (`docs/P12_GATE.md:12`); erratum §248(e) `ARCHITECT VERIFICATION: PASS` (`docs/P12_GATE.md:13`) | `tests/test_d_optimal_layer_248.py::test_d_optimal_layer_finite_difference`, `test_d_optimal_layer_quadratic`, `test_d_optimal_layer_duplicate`; `tests/test_d_layer_degenerate_275.py::test_d_optimal_layer_rounded_zero_gap_is_not_certified` |
| **H2** | One-sided directional derivative QP under linear independence (LI) of active rank-one matrices | `docs/P12_GATE.md` §278(a) | `6228eff` (PR #1957) | `ARCHITECT VERIFICATION: PASS ([Math] #1922 Q1–Q4).` (`docs/P12_GATE.md:62`) | `tests/test_d_directional_278.py::test_oracle_278b_signed_directions`, `test_reduction_275b_matches_autograd`, `test_independent_oracle_slsqp`, `test_dependent_active_matrices_raises` |
| **H3** | Explicit $p=2, m=3$ $C^1$ counterexample where even $M^*(t)$ has no directional derivative at $t=0$ | `docs/P12_GATE.md` §275(a) | `331b676` (PR #1928) | `ARCHITECT VERIFICATION: PASS ([Math] #1728 Q1, Q2; Q3 not used).` (`docs/P12_GATE.md:54`) | `tests/test_d_layer_degenerate_275.py::test_d_optimal_layer_no_directional_derivative_275a` |
| **H4** | One-solve bordered adjoint on active ray face $J = S_+ \cup \{i : \dot{w}_i > 0\}$ | `docs/P12_GATE.md` §278(c) | `6228eff` (PR #1957) | `ARCHITECT VERIFICATION: PASS ([Math] #1922 Q1–Q4).` (`docs/P12_GATE.md:62`) | none (verified in 50-digit arithmetic in `[Math] #1922` gate check to `1.3e-46`; no dedicated unit test in `tests/`) |
| **H5** | Perturbation error bound $\|\hat{u}-\dot{w}\| \le (\|\hat{b}-b\| + \|\hat{H}-H\|\|\dot{w}\|)/\hat{m}$ and float64 non-certifiability of $d_i = p$, $w_i^* = 0$ | `docs/P12_GATE.md` §278(d) | `6228eff` (PR #1957) | `ARCHITECT VERIFICATION: PASS ([Math] #1922 Q1–Q4).` (`docs/P12_GATE.md:62`) | `tests/test_d_layer_degenerate_275.py::test_d_optimal_layer_rounded_zero_gap_is_not_certified` (float64 non-certifiability; error bound verified on 180 perturbed designs in `[Math] #1922`, no dedicated unit test) |
| **H6** | Explicit D-optimal kink examples (duplicate candidate $p=2, m=3$; quadratic regression $p=3, m=5$) | `docs/P12_GATE.md` §248(b) | `9a33eff` (PR #1731) | `ARCHITECT VERIFICATION: PASS for (a)–(c) ([Math] #1708 Q1, Q2(b) example, Q3, Q4).` (`docs/P12_GATE.md:12`) | `tests/test_d_optimal_layer_248.py::test_d_optimal_layer_quadratic`, `test_d_optimal_layer_duplicate`; `tests/test_d_layer_degenerate_275.py::test_d_optimal_layer_degenerate_275b` |

## Distinctness Decision Summary (see `AUDIT.md`)

- **Decision:** `NARROW (final)` — Following `[Math] #2400` Q1–Q2 (`ARCHITECT VERIFICATION: PASS`), H2 (§278(a)) and H4–H6 (§278(c)–(d), §248(b)) are classified `classical up to specialisation` and stated for completeness, not claimed as new; L01's distinct central claim is a computable finite-gap exact-support/uniqueness certificate for D-optimal differentiation (§248(c), H1) and an explicit C¹ family whose unique optimal information matrix has no directional derivative (§275(a), H3).

## Numerical evidence (N1)

| Quantity / observation | Value | Source (`file@line`) |
|---|---|---|
| Layer demo host / software | AMD Ryzen 7 4800H (`AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`), Windows-11-10.0.26300-SP0, Python 3.14.6, `torch 2.15.0+cpu`, 1 CPU thread | `reports/p12-layer-demo/summary.md@L3,L7` |
| Layer demo grad check ($\theta = 0.5$) | `certified=True`, autograd `-1.200288`, central diff `-1.2002880001`, rel. err `8.56006e-11` | `reports/p12-layer-demo/summary.md@L13` |
| Layer demo grad check ($\theta = 2.0$) | `certified=True`, autograd `-0.300072`, central diff `-0.300072000026`, rel. err `8.56002e-11` | `reports/p12-layer-demo/summary.md@L14` |
| Layer demo 40-step descent | lr `0.25`; step 0 ($\theta = 2$, loss `0.37509`) to step 40 ($\theta = 3.41371431449$, loss `0.148216547953`); `certified=True`, support size `3` at all logged steps | `reports/p12-layer-demo/summary.md@L20,L24-L32` |
| Implicit vs unrolled host & reference | AMD Ryzen 7 4800H (8 physical cores / 16 logical CPUs), Windows-11-10.0.26300-SP0, Python 3.14.6, `torch 2.15.0+cpu`; central difference at `1e-6` using fresh approximate designs | `reports/p12-unrolled-vs-implicit/summary.md@L3,L7` |
| Implicit ($m=50, p=3$) | rel. err `2.02134e-08`, `certified=true` | `reports/p12-unrolled-vs-implicit/summary.md@L13`; `results.json@L13-L26` |
| Implicit ($m=1000, p=5$) | rel. err `7.88149e-07`, `certified=true` | `reports/p12-unrolled-vs-implicit/summary.md@L17`; `results.json@L77-L90` |
| Implicit ($m=10000, p=10$) | rel. err `2.19728e-08`, `certified=true` | `reports/p12-unrolled-vs-implicit/summary.md@L21`; `results.json@L141-L154` |
| Implicit ($m=100000, p=10$) | rel. err `4.97594e-08`, `certified=true` | `reports/p12-unrolled-vs-implicit/summary.md@L25`; `results.json@L200-L213` |
| Unrolled rows summary (12 total: 9 measured, 3 skipped > 8 GB cap) | rel. err `2.02e-08` to `2.88` for measured unrolled rows; `1000` and `10000` steps reach `2.02143e-08` at $m=50, p=3$ | `reports/p12-unrolled-vs-implicit/summary.md@L7,L14-L16,L18-L20,L22-L24,L26-L28,L30` |
| H3 counterexample test (`test_d_optimal_layer_no_directional_derivative_275a`) | $t_1 = e^{\pi/2 - 2\pi}$: $|M_{12}^*(t_1)/t_1 - 0.50004034975879| \le 10^{-6}$; $t_2 = e^{-\pi/2 - 2\pi}$: $|M_{12}^*(t_2)/t_2| \le 10^{-9}$ | `tests/test_d_layer_degenerate_275.py@L39-L41` |
| Float64 caveat test (`test_d_optimal_layer_rounded_zero_gap_is_not_certified`) | At $t = 0$ on §275(b), $w = ((1-z)/2, (1-z)/2, z)$ for $z \in \{10^{-16}, 10^{-13}, 10^{-9}\}$ returns `certified is False` | `tests/test_d_layer_degenerate_275.py@L44-L50` |

## Build

```bash
cd papers/L01 && latexmk -pdf main.tex
cd papers/L01/submission && latexmk -pdf main.tex
```
