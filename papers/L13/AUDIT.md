# L13 Literature Audit and Distinctness Decision

**Date:** 2026-12-27 UTC · **Cutoff:** `main` at `ce4c1e64`
**Scope:** Bayesian causal effect estimation under unknown noise variances (§279), finite-budget Bayes risk of nonadaptive intervention allocations (§280), and genie lower bounds / convex allocation certificates (§282) on known linear-Gaussian DAGs.

## 1. Search Log (all verified 2026-12-27 UTC via `search_web`)

| Query | Resolved Source / Identifier | Date (UTC) |
|---|---|---|
| `"Gelman" "Bayesian Data Analysis" 3rd edition 2013 CRC Press DOI` | CRC Press, DOI `10.1201/b16018` | 2026-12-27 |
| `"Bernardo" "Smith" "Bayesian Theory" 1994 Wiley DOI` | Wiley, DOI `10.1002/9780470316870` | 2026-12-27 |
| `"Chaloner" "Verdinelli" "Bayesian Experimental Design: A Review" 1995 Statistical Science DOI` | Project Euclid, DOI `10.1214/ss/1177009939` | 2026-12-27 |
| `"Ryan" "Drovandi" "McGree" "Pettitt" "A Review of Modern Computational Algorithms for Bayesian Optimal Design" 2016 DOI` | Wiley / ISR, DOI `10.1111/insr.12107` | 2026-12-27 |
| Reused verified record from `papers/L11/references.bib:117-125` | Statist. Sci. / arXiv `2302.14545`, DOI `10.1214/23-STS915` | 2026-12-27 |
| `"Pearl" "Causality: Models, Reasoning, and Inference" 2nd edition 2009 Cambridge DOI` | Cambridge Univ. Press, DOI `10.1017/CBO9780511803161` | 2026-12-27 |
| `"Henckel" "Perković" "Maathuis" "Graphical criteria for efficient total effect estimation" JRSSB 2022 DOI` | JRSSB, DOI `10.1111/rssb.12451` | 2026-12-27 |
| `"Hauser" "Bühlmann" "Two optimal strategies for active learning of causal models from interventional data" 2014 DOI` | Elsevier / arXiv `1205.4174`, DOI `10.1016/j.ijar.2013.11.007` | 2026-12-27 |
| `"Ghassami" "Salehkaleybar" "Kiyavash" "Bareinboim" "Budgeted Experiment Design for Causal Structure Learning" ICML 2018 arXiv` | PMLR 80 / arXiv `1709.03625` | 2026-12-27 |
| `"Agrawal" "Squires" "Yang" "Shanmugam" "Uhler" "ABCD-Strategy" AISTATS 2019 arXiv` | PMLR 89 / arXiv `1902.10347` | 2026-12-27 |
| `"Tigas" "Annadani" "Jesson" "Schölkopf" "Gal" "Bauer" "Interventions, Where and How" NeurIPS 2022 arXiv` | NeurIPS 2022 / arXiv `2203.02016` | 2026-12-27 |
| `"Active Bayesian Causal Inference" Toth Lorch NeurIPS 2022 arXiv` | NeurIPS 2022 / arXiv `2206.02063` | 2026-12-27 |
| `"Aglietti" "Lu" "Paleyes" "González" "Causal Bayesian Optimization" AISTATS 2020 arXiv` | AISTATS 2020 / arXiv `2005.11741` | 2026-12-27 |
| `"Sussex" "Makarchuk" "Krause" "Model-based Causal Bayesian Optimization" ICLR 2023 arXiv` | ICLR 2023 / arXiv `2211.10257` | 2026-12-27 |

## 2. Closest Prior Works (14 verified)

1. **Gelman et al. (2013)**, *Bayesian Data Analysis* (3rd ed.), DOI `10.1201/b16018` — Standard normal–inverse-gamma (NIG) conjugate linear regression posterior and marginal $t$-intervals. **Relation:** C1's node-level NIG conjugacy is classical; L13 specializes it to independent DAG nodes and path-product total-effect moments.
2. **Bernardo & Smith (1994)**, *Bayesian Theory*, DOI `10.1002/9780470316870` — Conjugate NIG inference and decision-theoretic Bayes risk for squared-error loss. **Relation:** Classical foundation for C1 (NIG posterior) and C2 ($R(n) = \mathbb{E}[\operatorname{Var}(\theta \mid D)]$); does not treat DAG path-product effects or genie bounds.
3. **Chaloner & Verdinelli (1995)**, *Bayesian Experimental Design: A Review*, Statist. Sci. 10(3), 273–304, DOI `10.1214/ss/1177009939` — Foundational review of Bayesian optimal design for linear and nonlinear models (Bayes A-/D-optimality, expected posterior variance). **Relation:** Classical baseline for C1(d) and C2; linear-model Bayes A-optimality is convex in design weights when regressors are fixed, whereas C2 shows nonlinear path-product effects with random downstream regressors break submodularity/convexity and defeat prior-mean linearization.
4. **Ryan et al. (2016)**, *A Review of Modern Computational Algorithms for Bayesian Optimal Design*, Int. Stat. Rev., DOI `10.1111/insr.12107` — Reviews Monte Carlo and approximation algorithms for Bayesian optimal design. **Relation:** Context for C2's Rao–Blackwellized estimator and Poisson relaxation; no SCM genie lower bound (C3).
5. **Rainforth et al. (2024)**, *Modern Bayesian Experimental Design*, Statist. Sci., DOI `10.1214/23-STS915`, arXiv `2302.14545` — Modern review of BOED, variational bounds, and sequential design. **Relation:** General BOED context for C2–C3; focuses on mutual information / EIG rather than exact Bayes-risk lower bounds for causal path effects.
6. **Pearl (2009)**, *Causality* (2nd ed.), DOI `10.1017/CBO9780511803161` — Structural causal models, $do$-interventions, and path-product total effects in linear DAGs. **Relation:** Defines the SCM semantics and mutilated-graph model used throughout C1–C3.
7. **Henckel, Perković & Maathuis (2022)**, *Graphical criteria for efficient total effect estimation via adjustment in causal linear models*, JRSSB 84(2), 579–599, DOI `10.1111/rssb.12451` — Characterizes minimum-variance adjustment sets for linear-SCM total effect estimation from observational data. **Relation:** Closest frequentist observational counterpart; does not design interventional allocations or derive finite-budget Bayesian risk bounds (C2–C3).
8. **Hauser & Bühlmann (2014)**, *Two optimal strategies for active learning of causal models from interventional data*, IJAR 55(4), 926–939, DOI `10.1016/j.ijar.2013.11.007` — Minimax/greedy intervention selection for DAG orientation (structure discovery). **Relation:** Structure-learning focus, unlike L13's known-DAG effect-estimation Bayes risk (C2–C3).
9. **Ghassami et al. (2018)**, *Budgeted Experiment Design for Causal Structure Learning*, ICML 2018 (PMLR 80, 1719–1728), arXiv `1709.03625` — Non-adaptive budgeted intervention design maximizing resolved edges; proves submodularity and $(1-1/e)$ greedy guarantee. **Relation:** Direct structural contrast to C2 (§280(b)), which proves that total-effect Bayes risk $R(n)$ is neither submodular nor supermodular so greedy has no approximation guarantee.
10. **Agrawal et al. (2019)**, *ABCD-Strategy: Budgeted Experimental Design for Targeted Causal Structure Discovery*, AISTATS 2019 (PMLR 89, 3400–3409), arXiv `1902.10347` — Budgeted Bayesian experimental design for causal structure discovery using submodular greedy selection. **Relation:** Targets structure discovery with submodular objectives; does not address total-effect Bayes-risk non-submodularity (C2) or genie lower bounds (C3).
11. **Tigas et al. (2022)**, *Interventions, Where and How? Experimental Design for Causal Models at Scale*, NeurIPS 2022, arXiv `2203.02016` — Scales Bayesian optimal experimental design (EIG) to nonlinear SCMs choosing intervention targets and values. **Relation:** Heuristic/variational EIG for causal discovery without exact finite-budget effect-risk certificates (C2–C3).
12. **Toth et al. (2022)**, *Active Bayesian Causal Inference*, NeurIPS 2022, arXiv `2206.02063` — Jointly infers graph and downstream causal queries using GP additive noise models and query-targeted EIG. **Relation:** Closest Bayesian query-targeted causal design work; uses approximate GP/EIG heuristics without exact NIG path moments (C1), non-submodularity proofs (C2), or certified simplex lower bounds (C3).
13. **Aglietti et al. (2020)**, *Causal Bayesian Optimization*, AISTATS 2020, arXiv `2005.11741` — Balances observation and intervention on a known DAG to optimize a target outcome via GP surrogates. **Relation:** Outcome optimization rather than total-effect Bayes-risk minimization or lower-bound certification (C2–C3).
14. **Sussex, Makarova & Krause (2023)**, *Model-based Causal Bayesian Optimization*, ICLR 2023, arXiv `2211.10257` — Propagates full-SCM epistemic uncertainty with cumulative regret bounds for causal optimization. **Relation:** Optimization regret for target maximization rather than finite-budget effect-estimation Bayes risk and genie convex certificates (C2–C3).

## 3. Distinctness Decision Table (E3)

| Claim | Gate § | Classification | Rationale |
|---|---|---|---|
| **C1** (NIG node posterior, exact effect moments, intervals, leading-order design) | §279 | `classical up to specialisation` | Conjugate NIG linear regression and marginal $t$/Chebyshev intervals are classical (Gelman et al. 2013; Bernardo & Smith 1994); specializing to independent known-DAG nodes and path-product moments (§272(d)) is straightforward and must not be claimed as new. |
| **C2** (Finite-budget Bayes risk $R(n)$ structure, non-submodularity, Poisson-relaxation gradient, prior-mean linearization failure) | §280 | `not covered` | While monotonicity and Rao–Blackwellization are classical, the exact linear-SCM total-effect Bayes-risk counterexample (neither submodular nor supermodular, refuting greedy guarantees unlike Ghassami et al. 2018 / Agrawal et al. 2019), non-convex Poisson-relaxation gradient, and prior-mean linearization degeneracy ($\bar{w}=0 \implies v \equiv 0$) are not covered in the audited works. |
| **C3** (Genie Bayes-risk lower bound $B(n)$, exact rational path-incidence moments, certified convex simplex program $B^*(N)$) | §282 | `not covered` | Exact rational prior-predictive path-moment computation $(A_j, B_{jT})$ paired with a rotated-cone convex program over $\Delta_{\mathcal{T}}$ and supporting-hyperplane certificate yielding a valid, non-vacuous finite-budget Bayes-risk lower bound is not covered in the audited works. |

### Decision Line
**Decision: `NARROW`** — Known NIG conjugacy (C1, §279) is classical up to specialisation and is not claimed as new; L13's distinct central claim is the exact finite-budget Bayes-risk structural characterization (non-submodularity/non-supermodularity, prior-mean linearization degeneracy, and Poisson-relaxation gradient; C2, §280) together with the exact-moment genie lower bound and its certified convex program over the allocation simplex (C3, §282) for causal effect estimation in known-DAG linear-Gaussian SCMs.
