# L01 — Directional Differentiability of D-Optimal Designs

**Working title:** *Support-Certified Differentiation, Non-Differentiability, and One-Sided Sensitivity of Finite-Candidate D-Optimal Designs*

**Status:** Maturity **M1** (target **M2** only after Architect review of #2404 and `ARCHITECT VERIFICATION: PASS` on `[Math] #2400`; maturity is not changed by this PR). Evidence cutoff: `main` at `a5cde79f`.

## Frozen Claim / Evidence Map (D1, #2404)

| ID | Candidate claim | Gate § | Merge SHA | Gate verification line (quoted from `docs/P12_GATE.md`) | Committed test / oracle |
|---|---|---|---|---|---|
| **H1** | Computable finite-gap support & uniqueness certificate for D-optimal differentiability | `docs/P12_GATE.md` §248(c) | `9a33eff` (PR #1731) | `ARCHITECT VERIFICATION: PASS for (a)–(c) ([Math] #1708 Q1, Q2(b) example, Q3, Q4).` (`docs/P12_GATE.md:12`) | `tests/test_d_optimal_layer_248.py::test_d_optimal_layer_finite_difference`, `test_d_optimal_layer_quadratic`, `test_d_optimal_layer_duplicate`; `tests/test_d_layer_degenerate_275.py::test_d_optimal_layer_rounded_zero_gap_is_not_certified` |
| **H2** | One-sided directional derivative QP under linear independence (LI) of active rank-one matrices | `docs/P12_GATE.md` §278(a) | `6228eff` (PR #1957) | `ARCHITECT VERIFICATION: PASS ([Math] #1922 Q1–Q4).` (`docs/P12_GATE.md:62`) | `tests/test_d_directional_278.py::test_oracle_278b_signed_directions`, `test_reduction_275b_matches_autograd`, `test_independent_oracle_slsqp`, `test_dependent_active_matrices_raises` |
| **H3** | Explicit $p=2, m=3$ $C^1$ counterexample where even $M^*(t)$ has no directional derivative at $t=0$ | `docs/P12_GATE.md` §275(a) | `331b676` (PR #1928) | `ARCHITECT VERIFICATION: PASS ([Math] #1728 Q1, Q2; Q3 not used).` (`docs/P12_GATE.md:54`) | `tests/test_d_layer_degenerate_275.py::test_d_optimal_layer_no_directional_derivative_275a` |
| **H4** | One-solve bordered adjoint on active ray face $J = S_+ \cup \{i : \dot{w}_i > 0\}$ | `docs/P12_GATE.md` §278(c) | `6228eff` (PR #1957) | `ARCHITECT VERIFICATION: PASS ([Math] #1922 Q1–Q4).` (`docs/P12_GATE.md:62`) | none (verified in 50-digit arithmetic in `[Math] #1922` gate check to `1.3e-46`; no dedicated unit test in `tests/`) |
| **H5** | Perturbation error bound $\|\hat{u}-\dot{w}\| \le (\|\hat{b}-b\| + \|\hat{H}-H\|\|\dot{w}\|)/\hat{m}$ and float64 non-certifiability of $d_i = p$, $w_i^* = 0$ | `docs/P12_GATE.md` §278(d) | `6228eff` (PR #1957) | `ARCHITECT VERIFICATION: PASS ([Math] #1922 Q1–Q4).` (`docs/P12_GATE.md:62`) | `tests/test_d_layer_degenerate_275.py::test_d_optimal_layer_rounded_zero_gap_is_not_certified` (float64 non-certifiability; error bound verified on 180 perturbed designs in `[Math] #1922`, no dedicated unit test) |
| **H6** | Explicit D-optimal kink examples (duplicate candidate $p=2, m=3$; quadratic regression $p=3, m=5$) | `docs/P12_GATE.md` §248(b) | `9a33eff` (PR #1731) | `ARCHITECT VERIFICATION: PASS for (a)–(c) ([Math] #1708 Q1, Q2(b) example, Q3, Q4).` (`docs/P12_GATE.md:12`) | `tests/test_d_optimal_layer_248.py::test_d_optimal_layer_quadratic`, `test_d_optimal_layer_duplicate`; `tests/test_d_layer_degenerate_275.py::test_d_optimal_layer_degenerate_275b` |

## Distinctness Decision Summary (see `AUDIT.md`)

- **Decision:** `NARROW (final)` — Following `[Math] #2400` Q1–Q2 (`ARCHITECT VERIFICATION: PASS`), H2 (§278(a)) and H4–H6 (§278(c)–(d), §248(b)) are classified `classical up to specialisation` and stated for completeness, not claimed as new; L01's distinct central claim is a computable finite-gap exact-support/uniqueness certificate for D-optimal differentiation (§248(c), H1) and an explicit C¹ family whose unique optimal information matrix has no directional derivative (§275(a), H3).

## Build

```bash
cd papers/L01 && latexmk -pdf main.tex
```
