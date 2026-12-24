# L01 Literature and Novelty Audit

**Date:** 2026-12-24
**Scope:** Directional (one-sided) differentiability of D-optimal designs on finite candidate sets, computable support certificates, and degenerate optima / lost support points.

## 1. Search Log

| Database / Tool | Query | Date | Notes |
|---|---|---|---|
| Web search (`search_web`) | `"directional differentiability" "optimal solutions" Shapiro 1988 OR Bonnans Shapiro Perturbation Analysis Optimization DOI` | 2026-12-24 | Resolved Bonnans & Shapiro (2000), Shapiro (1988) |
| Web search (`search_web`) | `Fiacco "Introduction to Sensitivity and Stability Analysis in Nonlinear Programming" 1983 OR Shapiro 1988` | 2026-12-24 | Resolved Shapiro (1988) DOI |
| Web search (`search_web`) | `Pukelsheim "Optimal Design of Experiments" SIAM 2006 DOI` | 2026-12-24 | Resolved Pukelsheim (2006) DOI |
| Web search (`search_web`) | `Jittorntrum 1984 DOI` | 2026-12-24 | Resolved Jittorntrum (1984) DOI |
| Web search (`search_web`) | `"Fedorov" "Theory of Optimal Experiments" 1972 OR "Silvey" "Optimal Design" 1980 DOI` | 2026-12-24 | Resolved Silvey (1980) DOI |
| Web search (`search_web`) | `"Robinson" "Strongly regular generalized equations" Mathematics of Operations Research 1980 DOI` | 2026-12-24 | Resolved Robinson (1980) DOI |
| Web search (`search_web`) | `"Kiefer" "Wolfowitz" "The equivalence of two extremum problems" 1960 DOI` | 2026-12-24 | Resolved Kiefer & Wolfowitz (1960) DOI |
| Web search (`search_web`) | `"Danskin" "The theory of max-min, with applications" SIAM 1966 DOI` | 2026-12-24 | Resolved Danskin (1966) DOI |
| Web search (`search_web`) | `"Dette" "Melas" "Pepelyshev" optimal design sensitivity Annals of Statistics DOI` | 2026-12-24 | Resolved Dette, Melas & Pepelyshev (2004) DOI |
| Web search (`search_web`) | `"Dontchev" "Rockafellar" "Implicit Functions and Solution Mappings" Springer 2009 OR 2014 DOI` | 2026-12-24 | Resolved Dontchev & Rockafellar (2009) DOI |
| Web search (`search_web`) | `"Kiefer" "General equivalence theory for optimum designs" Annals of Statistics 1974 DOI` | 2026-12-24 | Resolved Kiefer (1974) DOI |
| Web search (`search_web`) | `"Optimal Design for Nonlinear Response Models" Fedorov Leonov 2013 DOI` | 2026-12-24 | Resolved Fedorov & Leonov (2013) DOI |

*Note:* zbMATH and MathSciNet were not accessible from this environment; all 12 entries in `references.bib` were verified via publisher/DOI search results.

## 2. Closest Prior Works (12 verified)

1. **Kiefer & Wolfowitz (1960)** — *The Equivalence of Two Extremum Problems*, Can. J. Math. 12, 363–366, DOI `10.4153/CJM-1960-030-4`.
   - *Contribution:* Proves equivalence between D-optimality and minimax variance over the design space.
   - *Relation:* Supplies the $d_i(w^*) \le p$ KKT condition underlying §248 and §278; no sensitivity or directional derivative.

2. **Kiefer (1974)** — *General Equivalence Theory for Optimum Designs (Approximate Theory)*, Ann. Statist. 2(5), 849–879, DOI `10.1214/aos/1176342810`.
   - *Contribution:* Generalizes directional-derivative optimality conditions across convex design criteria.
   - *Relation:* Foundation for active-set optimality conditions ($S_+ \subseteq S_0$); does not differentiate $w^*(\theta)$ with respect to candidate perturbations.

3. **Silvey (1980)** — *Optimal Design: An Introduction to the Theory for Parameter Estimation*, Chapman & Hall / Springer, DOI `10.1007/978-94-009-5912-5`.
   - *Contribution:* Classic monograph on approximate design theory and geometry of information matrices.
   - *Relation:* Standard reference for uniqueness of $M^*$ and non-uniqueness of $w^*$; no parametric perturbation or kink analysis.

4. **Pukelsheim (2006)** — *Optimal Design of Experiments*, SIAM, DOI `10.1137/1.9780898719109`.
   - *Contribution:* Comprehensive convex-analytic treatment of optimal design optimality and duality.
   - *Relation:* Baseline for information-matrix optimality; does not establish computable finite-gap support certificates (§248 (c)) or one-sided derivatives (§278).

5. **Fedorov & Leonov (2013)** — *Optimal Design for Nonlinear Response Models*, CRC Press, DOI `10.1201/b15054`.
   - *Contribution:* Modern treatment of optimal design for nonlinear response models and numerical algorithms.
   - *Relation:* Context for parametric local designs; does not address differentiable design layers or degenerate-optimum directional derivatives.

6. **Dette, Melas & Pepelyshev (2004)** — *Optimal designs for a class of nonlinear regression models*, Ann. Statist. 32(5), 2142–2167, DOI `10.1214/009053604000000382`.
   - *Contribution:* Uses an implicit-function / functional approach to analyze parameter dependence of optimal designs in structured nonlinear regression.
   - *Relation:* Closest optimal-design sensitivity precursor; treats analytic/smooth regression families rather than finite-candidate support certificates or lost-support QP derivatives.

7. **Danskin (1966)** — *The Theory of Max-Min, with Applications*, SIAM J. Appl. Math. 14(4), 641–664, DOI `10.1137/0114053`.
   - *Contribution:* Classical directional differentiability theorem for max-min value functions.
   - *Relation:* Background for directional derivatives of value functions; does not cover uniqueness or directional derivatives of optimal design weights $w^*(\theta)$.

8. **Robinson (1980)** — *Strongly Regular Generalized Equations*, Math. Oper. Res. 5(1), 43–62, DOI `10.1287/moor.5.1.43`.
   - *Contribution:* Characterizes Lipschitz stability and local uniqueness of solutions to parametric variational inequalities via strong regularity.
   - *Relation:* General optimization framework subsuming parametric KKT systems; L01 specializes the condition to the linear independence of $\{f_i f_i^\top : i \in S_0\}$ for D-optimal designs.

9. **Jittorntrum (1984)** — *Solution point differentiability without strict complementarity in nonlinear programming*, Math. Program. Study 21, 127–138, DOI `10.1007/BFb0121215`.
   - *Contribution:* Establishes directional differentiability of NLP solutions without strict complementarity via a tangent-cone quadratic program.
   - *Relation:* Direct theoretical precursor to **H2** (§278); L01 instantiates the QP explicitly for D-optimal designs with Hessian $H_{ij} = (f_i^\top R f_j)^2$ and notes the adjoint form.

10. **Shapiro (1988)** — *Perturbation theory of nonlinear programs when the set of optimal solutions is not a singleton*, Appl. Math. Optim. 18(1), 215–229, DOI `10.1007/BF01443585`.
    - *Contribution:* Analyzes directional differentiability and perturbation expansions of nonlinear programs with non-unique solutions.
    - *Relation:* Explains the theoretical setting behind §275 (a) (non-unique weights at duplicate candidates); L01 gives an explicit $p=2, m=3$ $C^1$ D-optimal counterexample with no directional derivative.

11. **Bonnans & Shapiro (2000)** — *Perturbation Analysis of Optimization Problems*, Springer, DOI `10.1007/978-1-4612-1394-9`.
    - *Contribution:* Authoritative monograph on directional differentiability of optimal value functions and optimal solutions under second-order conditions.
    - *Relation:* General theory covering **H2**'s QP structure; does not give the finite-gap D-optimal support certificate (§248 (c)) or floating-point caveats (§278 (d)).

12. **Dontchev & Rockafellar (2009)** — *Implicit Functions and Solution Mappings*, Springer, DOI `10.1007/978-0-387-87821-8`.
    - *Contribution:* Variational-analysis theory of solution mappings, strong metric regularity, and sensitivity.
    - *Relation:* Provides the rigorous backdrop for **H1**/**H2** solution-map regularity.

### NOT_VERIFIED
- Fiacco (1983) book record DOI (`10.1016/C2013-0-05245-1`) omitted from `references.bib` pending direct publisher verification.
- Fedorov (1972) monograph predates DOI assignment; omitted from `references.bib`.

## 3. Claim-by-Claim Verdict Table

| Claim | Closest Prior Work | Precise Difference | Verdict |
|---|---|---|---|
| **H1:** Computable support certificate (§248 (c)) for D-optimal design differentiability + kink examples (§248 (b)) | Robinson (1980); Dette, Melas & Pepelyshev (2004); Pukelsheim (2006) | The bordered KKT implicit derivative (§248 (a)) is standard. The explicit finite-gap Lambert-$W$ eigenvalue enclosure $a M_0 \preceq M^* \preceq b M_0$ giving a computable sufficient certificate of the exact support $S$ and uniqueness is specialized to D-optimal designs and not found verbatim in the audited works. | **PARTIAL** (KKT derivative KNOWN; §248 (c) computable certificate PLAUSIBLY NEW) |
| **H2:** One-sided directional derivatives at degenerate optima with independent active matrices (§275, §278) | Jittorntrum (1984); Shapiro (1988); Bonnans & Shapiro (2000) | Directional differentiability without strict complementarity via a QP is **known** in general NLP theory. The concrete D-optimal $C^1$ counterexample (§275 (a)), explicit specialization $H_{ij} = (f_i^\top R f_j)^2$ with adjoint formula (§278 (a)–(c)), and error-propagation bound (§278 (d)) are specialized formulations. | **PARTIAL** (general QP theory KNOWN; D-optimal specialization & counterexample PLAUSIBLY NEW) |

## 4. Gap Statement

General parametric optimization theory (Robinson 1980; Jittorntrum 1984; Shapiro 1988; Bonnans & Shapiro 2000; Dontchev & Rockafellar 2009) establishes directional differentiability without strict complementarity via tangent-cone quadratic programs. However, those abstract results neither provide a computable finite-gap certificate of the exact optimal support of a D-optimal design from an approximate solver iterate nor explicitly characterize failure and one-sided derivatives for finite-candidate D-optimal layers. L01 bridges that gap with the §248 (c) Lambert-$W$ support certificate, an explicit $p=2, m=3$ $C^1$ counterexample where even $M^*(\theta)$ lacks a directional derivative (§275 (a)), and the explicit §278 QP, adjoint, and perturbation bound under linear independence of active rank-one matrices.
