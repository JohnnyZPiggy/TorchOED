# L01 Literature and Novelty Audit

**Date:** 2026-12-24
**Scope:** Directional (one-sided) differentiability of D-optimal designs on finite candidate sets, computable support certificates, and degenerate optima / lost support points.

## 1. Search Log

| Database / Tool | Query | Date | Notes |
|---|---|---|---|
| Web search (`search_web`) | `"directional differentiability" "optimal solutions" Shapiro 1988 OR Bonnans Shapiro Perturbation Analysis Optimization DOI` | 2026-12-24 | Resolved Bonnans & Shapiro (2000), Shapiro (1988) |
| Web search (`search_web`) | `Fiacco "Sensitivity analysis for nonlinear programming using penalty methods" 1976 DOI` | 2026-12-24 | Resolved Fiacco (1976) DOI `10.1007/BF01580677`; Fiacco (1983) book record remains NOT_VERIFIED |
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
| Web search (`search_web`) | `"Pronzato" 2003 "Removing non-optimal support points" OR "Harman" "Pronzato" 2007 DOI` | 2026-12-24 | Reused verified records from `papers/L07/references.bib` (Pronzato 2003, Harman & Pronzato 2007) |

*Note:* zbMATH and MathSciNet were not accessible from this environment; all 15 entries in `references.bib` were verified via publisher/DOI search results (Pronzato 2003 and Harman & Pronzato 2007 reused from `papers/L07/references.bib`).

## 2. Closest Prior Works (15 verified)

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
   - *Contribution:* Derives local E- and c-optimal designs supported at Chebyshev points for a class of nonlinear regression models.
   - *Relation:* Background on structured optimal designs in nonlinear regression; does not provide an implicit-function/sensitivity method or finite-candidate support certificates.

7. **Danskin (1966)** — *The Theory of Max-Min, with Applications*, SIAM J. Appl. Math. 14(4), 641–664, DOI `10.1137/0114053`.
   - *Contribution:* Classical directional differentiability theorem for max-min value functions.
   - *Relation:* Background for directional derivatives of value functions; does not cover uniqueness or directional derivatives of optimal design weights $w^*(\theta)$.

8. **Robinson (1980)** — *Strongly Regular Generalized Equations*, Math. Oper. Res. 5(1), 43–62, DOI `10.1287/moor.5.1.43`.
   - *Contribution:* Characterizes Lipschitz stability and local uniqueness of solutions to parametric variational inequalities via strong regularity.
   - *Relation:* General optimization framework subsuming parametric KKT systems; L01 specializes the condition to the linear independence of $\{f_i f_i^\top : i \in S_0\}$ for D-optimal designs.

9. **Jittorntrum (1984)** — *Solution point differentiability without strict complementarity in nonlinear programming*, Math. Program. Study 21, 127–138, DOI `10.1007/BFb0121215`.
   - *Contribution:* Establishes directional differentiability of NLP solutions without strict complementarity via a tangent-cone quadratic program.
   - *Relation:* Direct theoretical precursor to **H2** (§278); L01 instantiates the QP explicitly for D-optimal designs with Hessian $H_{ij} = (f_i^\top R f_j)^2$ and notes the adjoint form.

10. **Shapiro (1988)** — *Perturbation theory of nonlinear programs when the set of optimal solutions is not a singleton*, Appl. Math. Optim. 18(1), 215–229, DOI `10.1007/BF01443623`.
    - *Contribution:* Analyzes directional differentiability and perturbation expansions of nonlinear programs with non-unique solutions.
    - *Relation:* Explains the theoretical setting behind §275 (a) (non-unique weights at duplicate candidates); L01 gives an explicit $p=2, m=3$ $C^1$ D-optimal counterexample with no directional derivative.

11. **Bonnans & Shapiro (2000)** — *Perturbation Analysis of Optimization Problems*, Springer, DOI `10.1007/978-1-4612-1394-9`.
    - *Contribution:* Authoritative monograph on directional differentiability of optimal value functions and optimal solutions under second-order conditions.
    - *Relation:* General theory covering **H2**'s QP structure; does not give the finite-gap D-optimal support certificate (§248 (c)) or floating-point caveats (§278 (d)).

12. **Dontchev & Rockafellar (2009)** — *Implicit Functions and Solution Mappings*, Springer, DOI `10.1007/978-0-387-87821-8`.
    - *Contribution:* Variational-analysis theory of solution mappings, strong metric regularity, and sensitivity.
    - *Relation:* Provides the rigorous backdrop for **H1**/**H2** solution-map regularity.

13. **Pronzato (2003)** — *Removing non-optimal support points in D-optimum design algorithms*, Statist. Probab. Lett. 63(3), 223–228, DOI `10.1016/S0167-7152(03)00081-6`.
    - *Contribution:* Uses the duality gap of an iterate to derive a safe criterion eliminating non-optimal support points in D-optimal design algorithms.
    - *Relation:* Direct precursor to **H1** (§248 (c)): eliminating non-support points from a duality gap is **known**, whereas §248 (c) adds the exact-support/uniqueness certificate and bounds required for differentiability.

14. **Harman & Pronzato (2007)** — *Improvements on removing non-optimal support points in D-optimum design algorithms*, Statist. Probab. Lett. 77(1), 90–94, DOI `10.1016/j.spl.2006.05.014`.
    - *Contribution:* Tightens Pronzato's (2003) gap-based elimination inequality for removing non-optimal candidate points in D-optimal design.
    - *Relation:* Direct precursor to **H1** (§248 (c)); eliminates non-support points safely, but does not certify strict complementarity or uniqueness for the restricted KKT derivative.

15. **Fiacco (1976)** — *Sensitivity analysis for nonlinear programming using penalty methods*, Math. Program. 10, 287–311, DOI `10.1007/BF01580677`.
    - *Contribution:* Establishes first-order sensitivity analysis of local solutions and Lagrange multipliers in parametric nonlinear programming via penalty/barrier methods under second-order sufficient conditions.
    - *Relation:* Classical precursor to parametric KKT differentiation (**H1**/**H2**); does not provide finite-candidate D-optimal support certificates or degenerate lost-support QPs.

### NOT_VERIFIED
- Fiacco (1983) book record DOI (`10.1016/C2013-0-05245-1`) omitted from `references.bib` pending direct publisher verification.
- Fedorov (1972) monograph predates DOI assignment; omitted from `references.bib`.

## 3. Claim-by-Claim Verdict Table

| Claim | Closest Prior Work | Precise Difference | Verdict |
|---|---|---|---|
| **H1:** Computable support certificate (§248 (c)) for D-optimal design differentiability + kink examples (§248 (b)) | Robinson (1980); Pronzato (2003); Harman & Pronzato (2007); Pukelsheim (2006) | The bordered KKT implicit derivative (§248 (a)) and gap-based elimination of non-support points (Pronzato 2003; Harman & Pronzato 2007) are **known**. The explicit finite-gap Lambert-$W$ eigenvalue enclosure $a M_0 \preceq M^* \preceq b M_0$ giving a computable sufficient certificate of the exact support $S$ and uniqueness for differentiability is specialized to D-optimal designs and not found verbatim in the audited works. | **PARTIAL** (KKT derivative and non-support elimination KNOWN; §248 (c) exact-support/uniqueness certificate PLAUSIBLY NEW) |
| **H2:** One-sided directional derivatives at degenerate optima with independent active matrices (§275, §278) | Jittorntrum (1984); Shapiro (1988); Bonnans & Shapiro (2000) | Directional differentiability without strict complementarity via a QP is **known** in general NLP theory. The concrete D-optimal $C^1$ counterexample (§275 (a)), explicit specialization $H_{ij} = (f_i^\top R f_j)^2$ with adjoint formula (§278 (a)–(c)), and error-propagation bound (§278 (d)) are specialized formulations. | **PARTIAL** (general QP theory KNOWN; D-optimal specialization & counterexample PLAUSIBLY NEW) |

## 4. Gap Statement

General parametric optimization theory (Fiacco 1976; Robinson 1980; Jittorntrum 1984; Shapiro 1988; Bonnans & Shapiro 2000; Dontchev & Rockafellar 2009) establishes directional differentiability without strict complementarity via tangent-cone quadratic programs, and gap-based safe elimination of non-optimal support points in D-optimal design is well known (Pronzato 2003; Harman & Pronzato 2007). However, those results do not combine a finite-gap exact-support/uniqueness certificate for differentiating finite-candidate D-optimal layers from an approximate iterate with an explicit characterization of failure and one-sided derivatives at degenerate optima. L01 bridges that gap with the §248 (c) Lambert-$W$ support certificate and bounds, an explicit $p=2, m=3$ $C^1$ counterexample where even $M^*(\theta)$ lacks a directional derivative (§275 (a)), and the explicit §278 QP, adjoint, and perturbation bound under linear independence of active rank-one matrices.

## M2 distinctness decision (#2399)

### Verbatim classical-source check (checked 2026-12-27 UTC)

Per #2404 D2, verbatim theorem statements, theorem numbers, page numbers, and hypothesis lists must be quoted directly from opened sources and never paraphrased from memory:

- **Robinson (1980, DOI `10.1287/moor.5.1.43`):** `NOT_VERIFIED` — paywalled INFORMS/JSTOR full text could not be opened directly in this environment to quote Theorem 2.1 / Theorem 4.1 verbatim with exact page numbers and hypothesis list.
- **Jittorntrum (1984, DOI `10.1007/BFb0121215`):** `NOT_VERIFIED` — paywalled Springer *Math. Program. Study* 21 chapter could not be opened directly in this environment to quote the directional-differentiability theorem verbatim with exact page numbers and hypothesis list.
- **Shapiro (1988, DOI `10.1007/BF01443623`):** `NOT_VERIFIED` — paywalled Springer *Appl. Math. Optim.* 18(1) article could not be opened directly in this environment to quote the non-singleton perturbation theorem verbatim with exact page numbers and hypothesis list.
- **Bonnans & Shapiro (2000, DOI `10.1007/978-1-4612-1394-9`):** `NOT_VERIFIED` — paywalled Springer monograph could not be opened directly in this environment to quote Theorem 5.53 / Section 5.3 verbatim with exact page numbers and hypothesis list.

### Claim-by-claim distinctness table (H1–H6)

| Claim | Gate § | Verdict | Reason |
|---|---|---|---|
| **H1** (support & uniqueness certificate) | §248(c) | `not covered` | Non-support elimination (Pronzato 2003; Harman & Pronzato 2007) is classical, but the finite-gap Lambert-$W$ enclosure $aM_0 \preceq M^* \preceq bM_0$ plus $\sigma_{\min}(T)$ exact-support/uniqueness differentiability certificate is not covered in the audited works. |
| **H2** (one-sided derivative QP under (LI)) | §278(a) | `UNDECIDED (awaits [Math] #2400)` **`[UNVERIFIED]`** | Equivalence of (LI) with Robinson's SSOSC and whether §278(a) is a corollary of Robinson (1980) / Jittorntrum (1984) / Bonnans & Shapiro (2000) is open in `[Math] #2400` (no `ARCHITECT VERIFICATION: PASS` yet). |
| **H3** ($C^1$ counterexample, no directional derivative) | §275(a) | `not covered` | Explicit $p=2, m=3$ $C^1$ D-optimal family whose unique $M^*(t)$ has no directional derivative at $t=0$ (oscillating between limits $1/2$ and $0$); not covered in audited works. |
| **H4** (one-solve adjoint on active face $J$) | §278(c) | `classical up to specialisation` **`[UNVERIFIED]`** | Standard KKT linear-system adjoint specialized to the D-optimal Gram block $H_{JJ}$ and loss gradient $G = \partial\ell/\partial M$; active-ray face $J$ depends on H2 (`[Math] #2400`). |
| **H5** (QP perturbation bound & float64 caveat) | §278(d) | `classical up to specialisation` | Strongly-convex QP error bound specialized to approximate D-optimal layers, paired with the explicit negative result that a positive float64 gap cannot certify $d_i = p$ or $w_i^* = 0$. |
| **H6** (kink examples) | §248(b) | `classical up to specialisation` | Explicit D-optimal instantiations (duplicate candidate and 5-point quadratic design) demonstrating active-set kinks. |

### Decision line

**Decision: `NARROW`** — Because H2 (§278(a)) is `UNDECIDED (awaits [Math] #2400)` `[UNVERIFIED]` and the four classical NLP sources are `NOT_VERIFIED` for verbatim quotes, L01 narrows its claimed contribution to computable exact-support/uniqueness differentiability certificates (§248(c), H1), the explicit $C^1$ non-differentiability counterexample (§275(a), H3), and D-optimal layer specializations for adjoints, perturbation bounds, and float64 non-certifiability caveats (§278(c)–(d), §248(b), H4–H6), marking H2 and H2-dependent statements `[UNVERIFIED]` until `[Math] #2400` receives `ARCHITECT VERIFICATION: PASS`.
