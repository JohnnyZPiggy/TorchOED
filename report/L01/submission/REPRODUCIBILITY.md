# Reproducibility & Code Availability — L01

- **Public repository:** https://github.com/JohnnyZPiggy/TorchOED
- **Frozen evidence cutoff:** M6 revision commit `c0766b50` (registry `3c7bb616`). No new experiments were run for this journal package.

## Gate Verifications, Tests, and Reports (copied from `papers/L01/README.md`)
- **Theorem `thm:cert` & Remark `rem:full-col-rank` (H1):** `docs/P12_GATE.md` §248(c),(e), merged `9a33eff` (PR #1731) and erratum §248(e) in `c0766b50` (PR #2431). Tests: `tests/test_d_optimal_layer_248.py::test_d_optimal_layer_finite_difference`, `test_d_optimal_layer_quadratic`, `test_d_optimal_layer_duplicate`; `tests/test_d_layer_degenerate_275.py::test_d_optimal_layer_rounded_zero_gap_is_not_certified`.
- **Proposition `prop:counterexample` (H3):** `docs/P12_GATE.md` §275(a), merged `331b676` (PR #1928). Test: `tests/test_d_layer_degenerate_275.py::test_d_optimal_layer_no_directional_derivative_275a`.
- **Classical sensitivity specialisations (H2/H4/H5, companion technical version):** `docs/P12_GATE.md` §278(a)–(d), merged `6228eff` (PR #1957). Tests: `tests/test_d_directional_278.py::test_oracle_278b_signed_directions`, `test_reduction_275b_matches_autograd`, `test_independent_oracle_slsqp`, `test_dependent_active_matrices_raises`.
- **Merged CPU reports:** `reports/p12-layer-demo/summary.md` and `reports/p12-unrolled-vs-implicit/{summary.md,results.json}` (AMD Ryzen 7 4800H, Windows-11-10.0.26300-SP0, Python 3.14.6, `torch 2.15.0+cpu`).

## PDF Rebuild Commands
```bash
cd papers/L01 && latexmk -pdf main.tex
cd papers/L01/submission && latexmk -pdf main.tex
```

## Non-Machine-Certified Scope
Theorem `thm:cert` is an exact-arithmetic theorem. In IEEE 754 float64 (`src/torchoed/solvers/differentiable.py`), `certified=True` is an empirical observation without outward rounding, not a machine proof. Similarly, positive float64 duality gaps cannot certify $d_i(w^*) = p$ or $w_i^* = 0$ at degenerate optima, and the central-difference reference in `reports/p12-unrolled-vs-implicit/` uses fresh approximate designs rather than exact ground truth.
