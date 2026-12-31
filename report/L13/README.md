# L13 — Bayesian Causal Effect Estimation and Allocation Guarantees in Linear-Gaussian SCMs

**Status:** Maturity **M2** (audit PR #2413 `863134d6`); **complete short draft** written in `papers/L13/main.tex` / `main.pdf` (#2416, target **M5** at Architect review).
**Evidence cutoff:** `main` at `48e73636ef6b3e2f373e60d6082a4c0371648546` (after #2413 `863134d6`; 2026-12-28 UTC).
**Scope distinction:** L13 targets **causal effect estimation** ($\theta = \text{total effect}$ on a known DAG) under finite intervention budgets, *not* the L11 graph-information surrogate ratios for structure discrimination. Contributions **C2 (§280)** and **C3 (§282)** are proved in the **known-noise** model of Definition `def:risk`; the NIG Proposition (**C1, §279**) is a classical unknown-noise baseline to which C2 and C3 are **not** extended.

## Frozen Evidence Map (E1, #2405)

| ID | Candidate claim | Gate § | Merge SHA | Gate verification line (quoted from `docs/P16_GATE.md`) | Committed test / oracle (`path::name`) | Status |
|---|---|---|---|---|---|---|
| **C1** | Exact posterior effect moments, credible/Chebyshev intervals, and leading-order scaled design under unknown noise variances (NIG node posterior) | `docs/P16_GATE.md` §279 (`L57–64`) | `8bc8c52` (PR #1966) | `ARCHITECT VERIFICATION: PASS ([Math] #1941).` (`docs/P16_GATE.md:64`) | `tests/test_causal_unknown_noise_279.py::test_oracle_279e_chain`, `test_independent_oracle_quadrature`, `test_279d_allocation_equivalence`, `test_shape_le_1_and_validation` | `classical up to specialisation` (do not claim NIG conjugacy as new) |
| **C2** | Exact finite-budget Bayes risk $R(n) = \mathbb{E}[\operatorname{Var}(\theta \mid D)]$ of a nonadaptive allocation: unbiased Rao–Blackwellized estimator, non-submodularity / non-supermodularity counterexample, non-convex Poisson-relaxation gradient, and prior-mean linearization degeneracy | `docs/P16_GATE.md` §280 (`L66–73`) | `6860099` (PR #1979) | `ARCHITECT VERIFICATION: PASS ([Math] #1946 Q1, Q2, Q4; Q3 partial).` (`docs/P16_GATE.md:73`) | `tests/test_causal_bayes_risk_280.py::test_oracle_280e_chain`, `test_second_estimator_oracle_and_single_draw_parity`, `test_greedy_allocation_chain` | `not covered` (distinct structural contribution) |
| **C3** | Genie Bayes-risk lower bound $B(n) \le R(n)$, exact rational path-incidence moments $(A_j, B_{jT})$, and certified convex program $B^*(N) \le \min_{\sum n_T=N} R(n)$ over the allocation simplex | `docs/P16_GATE.md` §282 (`L75–81`) | `d8ff003` (PR #1997) | `ARCHITECT VERIFICATION: PASS ([Math] #1963 Q1–Q4 and follow-up).` (`docs/P16_GATE.md:81`) | `tests/test_causal_risk_bound_282.py::test_five_node_oracle_and_convex_bound`, `test_chain_all_allocations_and_convex_bound`, `test_bound_validity_against_bayes_risk`, `test_A_independent_oracle_total_effect_gradient` | `not covered` (distinct allocation-guarantee contribution) |

### Accepted End-to-End Effect Workflow Evidence (PR #1967, merge `2d2fe35`)
- **Code:** `src/torchoed/causal.py` (NIG posterior, Bayes risk, genie bound, convex program); `examples/p16_effect_workflow.py`.
- **Report:** `reports/p16-effect-workflow/summary.md` (`L1–39`, `results.json`; known-noise 3-stage effect workflow, 1000 replicates, AMD Ryzen 7 4800H):
  - Calibration holds across all 12 case-policy pairs (`|z| <= 2.18`, `summary.md:35`); empirical `mean +- 1.96 sd` coverage `0.937–0.960` (`summary.md:36`).
  - `adaptive` reduces mean posterior variance vs. `uniform` on all 3 cases (`-0.010243`, `-0.040584`, `-0.013797`, `summary.md:37`) and beats `observational` on P16-C3 (`0.040120` vs `0.047588` mean variance; `0.034691` vs `0.049199` MSE, `summary.md:39`).
  - Negative/boundary finding: `observational` outperforms `adaptive` on P16-C1 and P16-C2 because stage-1 uniform interventions discard downstream observations (`summary.md:39`).

## Distinctness Decision Summary (see `AUDIT.md`)
- **Decision:** `NARROW` — NIG conjugacy (C1, §279) is classical up to specialisation; L13 narrows its distinct central claim to the finite-budget Bayes-risk structural characterization (C2, §280) and the exact-moment genie lower bound with its certified simplex convex program (C3, §282) for causal effect estimation on known linear-Gaussian DAGs.

## Manuscript Map (`papers/L13/main.tex`, #2416)
- **§1 Introduction:** Problem statement, two distinct contributions (§280, §282), classical baseline (§279), positioning vs. submodular structure learning (Ghassami et al. 2018; Agrawal et al. 2019) and submodularity-ratio literature (Das & Kempe 2011; Bian et al. 2017; no $(\gamma,\alpha)$ guarantee claimed for $R(n)$).
- **§2 Setting, Notation, and Classical NIG Baseline:** Linear-Gaussian SCM on known DAG, Definition~\ref{def:risk} ($R(n)$), Proposition~\ref{prop:nig} (classical up to specialisation, §279(a)–(d) and §272(d)), §279(e) exact rational chain oracle.
- **§3 Structure of the Finite-Budget Bayes Risk (§280):** Proposition~\ref{prop:estimators} (§280(a)), Theorem~\ref{thm:structure} (§280(b),(h) monotonicity; three-node chain non-submodularity and single-edge in-model non-supermodularity on two different models), Proposition~\ref{prop:poisson} (§280(c) Poisson relaxation gradient & non-convexity), Proposition~\ref{prop:linearization} (§280(d) Q3 partial: prior-mean linearization degeneracy, two-edge identity, Jensen inequality; no general $v$ vs. $R$ ordering claimed).
- **§4 Genie Lower Bound and Certified Simplex Allocation (§282):** Theorem~\ref{thm:genie} (§282(a) $B(n) \le R(n)$), Proposition~\ref{prop:moments} (§282(b) exact rational path-incidence moments), Theorem~\ref{thm:convex} (§282(c) rotated-cone convex program $B^*(N)$ and supporting-hyperplane certificate).
- **§5 Numerical Evidence:** §280(e) and §282(d) chain and five-node DAG oracles; merged known-noise workflow report (`reports/p16-effect-workflow/summary.md`, calibration, coverage, adaptive vs. uniform/observational).
- **§6 Limitations and Negative Results:** Known DAG, linear-Gaussian SCM, observational-beats-adaptive on P16-C1/C2, $B/R$ Jensen gap, §280(d) partial status, no adaptive guarantee beyond report.
- **§7 Related Work:** 19 verified references from `AUDIT.md` / `references.bib`.
