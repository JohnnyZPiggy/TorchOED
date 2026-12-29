# Reproducibility & Code Availability — L13

- **Public repository:** https://github.com/JohnnyZPiggy/TorchOED
- **Frozen evidence cutoff:** M6 revision commit `e245fdfb` (registry `3c7bb616`; `main` merged at `ecb8040a`) plus gate clarification §280(h) committed in this PR (`1240b08`). No new experiments were run. `papers/L13/submission/main.tex` is the *Statistics & Probability Letters* Letter package; `papers/L13/main.tex` is the full supplementary technical version.

## Gate Verifications, Tests, and Reports (copied from `papers/L13/README.md`)
- **C1 (classical NIG baseline, §279):** `docs/P16_GATE.md` §279 (`8bc8c52`, PR #1966; §279(g) in `e245fdfb`). Tests: `tests/test_causal_unknown_noise_279.py::test_oracle_279e_chain`, `test_independent_oracle_quadrature`, `test_279d_allocation_equivalence`, `test_shape_le_1_and_validation`.
- **C2 (finite-budget Bayes risk structure, §280):** `docs/P16_GATE.md` §280 (`6860099`, PR #1979; §280(g) in `e245fdfb`; §280(h) in `1240b08`). Tests: `tests/test_causal_bayes_risk_280.py::test_oracle_280e_chain`, `test_second_estimator_oracle_and_single_draw_parity`, `test_greedy_allocation_chain`.
- **C3 (genie lower bound & convex program, §282):** `docs/P16_GATE.md` §282 (`d8ff003`, PR #1997). Tests: `tests/test_causal_risk_bound_282.py::test_five_node_oracle_and_convex_bound`, `test_chain_all_allocations_and_convex_bound`, `test_bound_validity_against_bayes_risk`, `test_A_independent_oracle_total_effect_gradient`.
- **Merged CPU workflow report:** `reports/p16-effect-workflow/summary.md` & `results.json` (PR #1967, `2d2fe35`; 1000 replicates, known-noise 3-stage workflow, AMD Ryzen 7 4800H).

## PDF Rebuild Commands
```bash
cd papers/L13 && latexmk -pdf main.tex
cd papers/L13/submission && latexmk -pdf main.tex
```

## Non-Machine-Certified Scope
Theorem `thm:convex`'s supporting-hyperplane bound $\ell(\xi) \le B^*(N)$ holds in exact arithmetic. The reference implementation (`src/torchoed/causal.py`) evaluates sums, products, and $\arg\max$ in IEEE 754 float64 without directed rounding or interval arithmetic, so float64 values are not machine-certified enclosures. Quadrature values (`0.7259885528935537763`, `0.344320`, `0.194224`) are 30-digit numerical quadrature approximations; Monte Carlo risk estimates carry sampling uncertainty.
