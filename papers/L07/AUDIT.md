# L07 Literature and Novelty Audit

**Date:** 2026-12-23 (updated 2026-12-26 for M6 revision #2392)
**Working title:** *Optimality Certificates and Safe Screening for Standardized Maximin Experimental Design*
**Scope:** Finite-scenario standardized maximin (minimax-efficiency) optimal design, safe screening (including $\kappa_k$-free A/I leverage screening), lazy certified evaluation, outward floating-point enclosures, and supporting large-scale computation ($m = 10^6$).

## 1. Search Log

| Database / Tool | Query | Date | Notes |
|---|---|---|---|
| Web search (`search_web`) | `"maximin" OR "minimax" optimal experimental design Dette Fedorov Wong DOI` | 2026-12-23 | Found Dette (1997), Fedorov & Hackl (1997), Chen et al. (2017) |
| Web search (`search_web`) | `"standardized maximin" optimal design "duality" OR "efficiency" Dette Melas Wong` | 2026-12-23 | Found Dette (1997), Dette–Melas–Pepelyshev (2003) |
| Web search (`search_web`) | `Pronzato "removing inessential points" OR "safe screening" optimal experimental design DOI` | 2026-12-23 | Found Sagnol & Pronzato (2023) |
| Web search (`search_web`) | `"Removing inessential points in D-optimal" Harman Pronzato 2007 DOI` | 2026-12-23 | Resolved Harman & Pronzato (2007) |
| Web search (`search_web`) | `Pronzato 2003 "Removing non-optimal support points in D-optimum design algorithms" DOI` | 2026-12-23 | Resolved Pronzato (2003) |
| Web search (`search_web`) | `"minimax optimal designs" "semidefinite" Duarte Sagnol Wong DOI OR arXiv` | 2026-12-23 | Resolved Duarte, Sagnol & Wong (2018) |
| Web search (`search_web`) | `"maximin" "particle swarm optimization" optimal design Chen Wong 2017 OR Masoudi ICAOD DOI` | 2026-12-23 | Resolved Chen et al. (2017) |
| Web search (`search_web`) | `Masoudi Holling Wong 2019 "ICAOD" "imperialist competitive algorithm" optimal design DOI` | 2026-12-23 | Resolved Masoudi et al. (2019) |
| Web search (`search_web`) | `"Safe Screening Rules" "Lasso" El Ghaoui OR Fercoq Ndiaye OR Ndiaye 2017 GAP safe screening DOI` | 2026-12-23 | Resolved Ndiaye et al. (2017), Fercoq et al. (2015) |
| Web search (`search_web`) | `"Designing experiments with respect to 'standardized' optimality criteria" Dette 1997 DOI` | 2026-12-23 | Resolved Dette (1997) |
| Web search (`search_web`) | `"Determinant Maximization with Linear Matrix Inequality Constraints" Vandenberghe Boyd Wu 1998 DOI` | 2026-12-23 | Resolved Vandenberghe, Boyd & Wu (1998) |
| Web search (`search_web`) | `"Smooth minimization of non-smooth functions" Nesterov 2005 DOI` | 2026-12-23 | Resolved Nesterov (2005) |
| Web search (`search_web`) | `Rump "Verification methods: Rigorous results using floating-point arithmetic" Acta Numerica 2010 DOI` | 2026-12-23 | Resolved Rump (2010) |
| Web search (`search_web`) | `"On the Global Linear Convergence of Frank-Wolfe Optimization Variants" Lacoste-Julien Jaggi 2015 arXiv` | 2026-12-23 | Resolved Lacoste-Julien & Jaggi (2015) |
| arXiv API (`export.arxiv.org`) | `all:maximin AND all:"optimal design" AND all:algorithm` | 2026-12-23 | Checked recent preprints (Li–Kang–Deng 2020; Gao–Ye–Zeng 2023) |
| arXiv API (`export.arxiv.org`) | `all:"safe screening" AND all:"optimal design"` | 2026-12-23 | Returned Sagnol & Pronzato (2023) only |
| arXiv API (`export.arxiv.org`) | `all:"minimax" AND all:"optimal design" AND all:"semidefinite"` | 2026-12-23 | No direct competitor for certified maximin screening at $m = 10^6$ |
| arXiv API (`export.arxiv.org`) | `all:"El Ghaoui" OR ti:"safe feature elimination"` | 2026-12-23 | Resolved El Ghaoui et al. (2010) |
| Crossref API (`api.crossref.org`) | `works/10.1111/1467-9868.00056` | 2026-12-23 | Returned HTTP 429 rate-limit from this host |
| Web search (`search_web`, M6 #2392) | `"Removing inessential points in c- and A-optimal design" "Pronzato" "Sagnol" "10.1016/j.jspi.2020.11.011"` | 2026-12-26 | Verified JSPI Vol. 213, pp. 233–252 (2021), DOI `10.1016/j.jspi.2020.11.011`, HAL `https://hal.archives-ouvertes.fr/hal-02868664` |
| Web search (`search_web`, M6 #2392) | `"Maximin and Bayesian optimal designs for regression models" "Dette" "Haines" "Imhof" "Statistica Sinica" 2007` | 2026-12-26 | Verified Statistica Sinica 17(2), pp. 463–480 (2007), landing page `https://www3.stat.sinica.edu.tw/statistica/J17N2/J17N23/J17N23.html` |

*Note:* zbMATH and MathSciNet were not accessible from this environment. All bibliographic entries in `references.bib` were verified via publisher/repository search pages or arXiv API.

## 2. Closest Prior Works (18 verified)

1. **Dette (1997)** — *Designing experiments with respect to "standardized" optimality criteria*, JRSS B 59(1), 97–110, DOI `10.1111/1467-9868.00056`.
   - *Contribution:* Formalizes standardized optimality criteria invariant under linear transformations and scale changes, underpinning standardized maximin efficiency.
   - *Assumptions:* Exact arithmetic, continuous regression design space, exact local optima assumed as normalizers.
   - *Relation:* Foundation for **H1**; does not enclose approximate local optima or derive floating-point certificates.

2. **Pronzato (2003)** — *Removing non-optimal support points in D-optimum design algorithms*, Statistics & Probability Letters 63(3), 223–228, DOI `10.1016/S0167-7152(03)00081-6`.
   - *Contribution:* First exact elimination inequality for removing non-optimal candidate points during iterative D-optimal design.
   - *Assumptions:* Single-scenario D-optimality, nonsingular information matrix, exact arithmetic.
   - *Relation:* Direct precursor to **H2**; restricted to single-scenario D-optimality, no multi-scenario maximin or A-criterion screening.

3. **Harman & Pronzato (2007)** — *Improvements on removing non-optimal support points in D-optimum design algorithms*, Statistics & Probability Letters 77(1), 90–94, DOI `10.1016/j.spl.2006.05.014` (`arXiv:0706.4394`).
   - *Contribution:* Tightens Pronzato (2003) using the variance-function excess $\epsilon = \max_x d(\xi, x) - p$ to derive a sharp lower bound on $d(\xi, x_*)$ for any D-optimal support point.
   - *Assumptions:* Single-scenario D-optimality, compact candidate space, exact arithmetic.
   - *Relation:* Closest classical screening rule to **H2**; does not handle finite-scenario maximin D/A, non-optimal local normalizers, or deletion-loss bounds.

4. **Pronzato (2013)** — *A delimitation of the support of optimal designs for Kiefer's $\phi_p$-class of criteria*, Statistics & Probability Letters 83(12), 2721–2728, DOI `10.1016/j.spl.2013.09.009`.
   - *Contribution:* Derives support-delimitation inequalities for Kiefer's $\phi_p$-criteria (including A-optimality at $p=-1$ / $\phi_1$-type rules) that safely discard non-optimal candidate points.
   - *Assumptions:* Single-scenario linear model, exact arithmetic, no multi-scenario maximin normalizer enclosure.
   - *Relation:* Close classical precursor to §302 A-screening in **H2**; L07 extends screening to multi-scenario standardized maximin D and A with enclosed local normalizers and deletion-loss certification.

5. **Harman & Rosa (2019)** — *Removal of the points that do not support an E-optimal experimental design*, Statistics & Probability Letters 147, 83–89, `arXiv:1808.00731`.
   - *Contribution:* Safe elimination of candidate points that cannot support any E-optimal design in linear regression models, reducing large candidate sets prior to SDP solving.
   - *Assumptions:* Single-scenario E-optimality, uncorrelated linear observations, exact arithmetic.
   - *Relation:* Complementary single-criterion screening rule to **H2**; does not handle finite-scenario standardized maximin D/A, enclosed normalizers, or outward float64 lazy scans.

6. **Sagnol & Pronzato (2023)** — *Fast Screening Rules for Optimal Design via Quadratic Lasso Reformulation*, JMLR 24(307), 1–32, `arXiv:2310.08939`.
   - *Contribution:* Single-criterion Bayesian c/L (incl. A) screening; no D, no maximin. Reformulates optimal experimental design problems via quadratic Lasso / dual balls to apply fast safe screening rules, eliminating inessential candidates during optimization.
   - *Assumptions:* Single-criterion Bayesian c/L (incl. A) formulations, exact arithmetic, no D-optimality, no maximin, and no explicit standardized maximin efficiency ratio certificate.
   - *Relation:* Closest modern safe-screening work to **H2**; does not cover D-optimality, finite-scenario standardized maximin with enclosed normalizers, or outward floating-point lazy scans (**H3**).

7. **Duarte, Sagnol & Wong (2018)** — *An algorithm based on semidefinite programming for finding minimax optimal designs*, Computational Statistics & Data Analysis 119, 99–117, DOI `10.1016/j.csda.2017.09.008`.
   - *Contribution:* Solves minimax optimal designs over discretized parameter spaces via semidefinite programming (SDP) and exchange/cutting-plane schemes.
   - *Assumptions:* Moderate-size discretized design spaces tractable for interior-point SDP solvers; exact arithmetic assumed by SDP optimality conditions.
   - *Relation:* Closest optimization baseline for **H1/H4**; SDP solvers scale poorly to $m = 10^6$ candidates and do not provide outward float64 assembly/kernel certificates.

8. **Chen, Chen, Tung & Wong (2017)** — *Standardized maximim D-optimal designs for enzyme kinetic inhibition models*, Chemometrics and Intelligent Laboratory Systems 169, 79–86, DOI `10.1016/j.chemolab.2017.08.009`.
   - *Contribution:* Uses Particle Swarm Optimization (PSO) to compute standardized maximin D-optimal designs for 3- and 4-parameter nonlinear models.
   - *Assumptions:* Continuous low-dimensional design regions, metaheuristic nested optimization.
   - *Relation:* Contrasts with **H1/H4**; heuristic PSO provides no certified duality-gap ratio and targets small continuous spaces rather than $m = 10^6$ discrete candidates.

9. **Masoudi, Holling & Wong (2017)** — *Application of imperialist competitive algorithm to find minimax and standardized maximin optimal designs*, Computational Statistics & Data Analysis 113, 330–345, DOI `10.1016/j.csda.2016.06.014`.
   - *Contribution:* Applies the Imperialist Competitive Algorithm (ICA) metaheuristic to find minimax and standardized maximin optimal designs for nonlinear models; forms the core minimax basis of the `ICAOD` R package.
   - *Assumptions:* Low-dimensional nonlinear models, nested metaheuristic search without certified worst-case duality-gap ratio bounds.
   - *Relation:* Direct **H4** minimax/standardized-maximin software competitor; no safe screening, no certified normalizer enclosure, no $m = 10^6$ scale.

10. **Masoudi, Holling, Duarte & Wong (2019)** — *A Metaheuristic Adaptive Cubature Based Algorithm to Find Bayesian Optimal Designs for Nonlinear Models*, JCGS 28(4), DOI `10.1080/10618600.2019.1601097`.
    - *Contribution:* Bayesian-design context for the `ICAOD` R package (adaptive cubature + metaheuristic search for Bayesian optimal designs).
    - *Assumptions:* Low-dimensional nonlinear models; Bayesian (not minimax) criterion without certified ratio bounds.
    - *Relation:* Bayesian-design context alongside Masoudi et al. (2017).

11. **Vandenberghe, Boyd & Wu (1998)** — *Determinant Maximization with Linear Matrix Inequality Constraints*, SIAM J. Matrix Anal. Appl. 19(2), 499–533, DOI `10.1137/S0895479896303430`.
    - *Contribution:* Foundational convex interior-point theory and duality for $\log\det$ maximization under LMI constraints (including D-optimal design).
    - *Assumptions:* Interior-point solver with exact arithmetic assumptions; polynomial scaling in the number of variables $m$.
    - *Relation:* Duality foundation for **H1**; does not address active-set scaling to $m = 10^6$ or enclosed approximate local normalizers.

12. **Nesterov (2005)** — *Smooth minimization of non-smooth functions*, Mathematical Programming 103, 127–152, DOI `10.1007/s10107-004-0552-5`.
    - *Contribution:* Establishes smooth logsumexp approximations of $\max$ objectives with explicit bias bounds $t \log K$ and Lipschitz gradient bounds.
    - *Assumptions:* Convex sets and exact first-order oracles.
    - *Relation:* Underlying smoothing mechanism for §163 in **H1** (not claimed as novel by L07).

13. **Lacoste-Julien & Jaggi (2015)** — *On the Global Linear Convergence of Frank-Wolfe Optimization Variants*, NIPS 2015, `arXiv:1511.05932`.
    - *Contribution:* Proves global linear convergence of away-step and pairwise Frank-Wolfe on polytopes under geometric strong convexity conditions.
    - *Assumptions:* Exact linear minimization oracle (LMO) over a fixed polytope.
    - *Relation:* Theoretical basis for §164 away-step maximin continuation (not claimed as novel by L07); L07 adds certified lazy evaluation over $m = 10^6$ candidates.

14. **El Ghaoui, Viallon & Rabbani (2010)** — *Safe Feature Elimination in Sparse Supervised Learning*, `arXiv:1009.3515`.
    - *Contribution:* Introduces safe screening rules to discard features guaranteed to have zero weight at the optimum of sparse convex programs.
    - *Assumptions:* $\ell_1$-regularized regression / classification; dual feasible points.
    - *Relation:* Conceptual ancestor of safe screening (**H2**), different problem class from standardized maximin OED.

15. **Ndiaye, Fercoq, Gramfort & Salmon (2017)** — *Gap Safe Screening Rules for Sparsity Enforcing Penalties*, JMLR 18(128), 1–33, `arXiv:1611.05780`.
    - *Contribution:* Uses the duality gap to shrink safe regions dynamically, guaranteeing finite-time support identification.
    - *Assumptions:* Sparsity-enforcing convex penalties; exact duality gap evaluations.
    - *Relation:* Methodological analog of gap-shrinking screening (**H2**); L07 derives analogous gap-dependent Loewner/eigenvalue bounds specifically for finite-scenario maximin D/A without exact local optima.

16. **Rump (2010)** — *Verification methods: Rigorous results using floating-point arithmetic*, Acta Numerica 19, 287–449, DOI `10.1017/S096249291000005X`.
    - *Contribution:* Comprehensive survey of verified linear algebra, interval/outward-rounded arithmetic, and a posteriori matrix/SPD certification.
    - *Assumptions:* Standard IEEE-754 floating-point arithmetic and directed rounding or rigorous error bounds.
    - *Relation:* Theoretical basis for the outward error bounds in **H3** (§310/§311/§315); L07 adapts a posteriori `cholesky_inverse` and SPD tests into an active-set lazy scan and D/A/I ratio certificates for maximin OED.

17. **Pronzato & Sagnol (2021)** — *Removing inessential points in $c$- and A-optimal design*, Journal of Statistical Planning and Inference 213, 233–252, DOI `10.1016/j.jspi.2020.11.011` (checked via `https://doi.org/10.1016/j.jspi.2020.11.011` and `https://hal.archives-ouvertes.fr/hal-02868664`).
    - *Contribution:* Derives three screening inequalities for single-scenario $c$- and A-optimal design from the equivalence theorem and SOCP duality.
    - *Assumptions:* Single-scenario $c$/A-optimality, exact arithmetic, no multi-scenario maximin normalizer enclosure.
    - *Relation:* Direct single-scenario ($K=1$) reference for Theorem `thm:screen-a` and Proposition `prop:lev-screen` (§332); no single-scenario domination is claimed without proof (Prop. `prop:lev-screen` at $K=1$ is marked unresolved originality relative to Pronzato & Sagnol 2021).

18. **Dette, Haines & Imhof (2007)** — *Maximin and Bayesian optimal designs for regression models*, Statistica Sinica 17(2), 463–480 (checked via `https://www3.stat.sinica.edu.tw/statistica/J17N2/J17N23/J17N23.html`).
    - *Contribution:* Establishes the relationship between maximin optimal designs and Bayesian optimal designs with respect to least-favorable priors for regression models.
    - *Assumptions:* Classical exact-arithmetic regression design theory.
    - *Relation:* Positions finite-scenario standardized maximin design relative to Bayesian optimal design (Section `sec:screen-lit` and Related Work).

### NOT_VERIFIED (cited in context, not included in `references.bib`)
- **Dette, Melas & Pepelyshev (2003)** — *Standardized maximin E-optimal designs for the Michaelis-Menten model*, Statistica Sinica 13(4), 1147–1163 (no native DOI/arXiv ID resolved; JSTOR 24307165 noted in search).
- **Fedorov & Hackl (1997)** — *Model-Oriented Design of Experiments*, Springer (book, DOI not resolved in this run).
- **Fercoq, Gramfort & Salmon (2015)** — *Mind the duality gap: safer rules for the Lasso*, ICML PMLR 37:333–342, `arXiv:1505.03410`.

## 3. Claim-by-Claim Verdict Table

| Claim | Closest Prior Work | Precise Difference | Verdict |
|---|---|---|---|
| **H1:** Enclosed maximin D/A certificate from qualified local solves (§161/§162) | Dette (1997); Vandenberghe et al. (1998) | Standardized maximin efficiency and convex duality are classical; **enclosing unknown exact local normalizers via qualified local certificates** $(a_j, \beta_j)$ inside a valid simplex-multiplier lower bound $R(w)/R^*$ is not standard in Dette (1997) or SDP formulations. | **PARTIAL** (criterion & duality KNOWN; enclosed-normalizer certificate PLAUSIBLY NEW) |
| **H2:** Safe maximin D/A/I screening (§299/§302/§323), $\kappa_k$-free leverage rule (§332), & deletion-loss bound (§303/§308) | Harman & Pronzato (2007); Pronzato (2013); Harman & Rosa (2019); Pronzato & Sagnol (2021); Sagnol & Pronzato (2023); Ndiaye et al. (2017) | At $K=1$, D/A screening rules are **known ingredients** (Harman & Pronzato 2007; Pronzato 2013; Pronzato & Sagnol 2021), and Prop. `prop:lev-screen` (§332) at $K=1$ has **unresolved originality** relative to Pronzato & Sagnol (2021); no domination is claimed. For $K>1$, combining enclosed local normalizers, all-optima validity without uniqueness, zero-multiplier floors, and the $\kappa_k$-free leverage rule is a **new combination**. (§308 deletion feasibility on S1-M1/M2 is negative.) | **PARTIAL** ($K=1$ known / unresolved originality; $K>1$ enclosed-normalizer + $\kappa_k$-free combination NEW COMBINATION) |
| **H3:** Outward float64 lazy scan (§310/§311) & assembly-aware certified D ratio (§315) | Rump (2010) | Verified floating-point SPD/residual tests are classical (Rump 2010). Combining **a posteriori `cholesky_inverse` score envelopes, certified step factors $\bar\rho_k$, and explicit balanced-tree assembly error bounds** to certify a $10^{-6}$ maximin D ratio while skipping about 57–64% of $10^6$ candidates (from the report's mean `lazy_evaluated` values) is tailored and not covered in prior OED literature. | **PARTIAL** (verification primitives KNOWN; OED lazy-scan + ratio composition PLAUSIBLY NEW) |
| **H4:** Certified maximin at $m = 10^6$ on CPU and GPU | Duarte, Sagnol & Wong (2018); Chen et al. (2017); Masoudi, Holling & Wong (2017) | Prior minimax/maximin solvers use SDP or metaheuristics on small/moderate design spaces without $m = 10^6$ certified ratios. Measured S1-M2 wall-time ratios of `screen=True` vs `screen=False` **with the lazy scan on in both runs** (`reports/s1-certified-lazy-gpu/summary.md`) are `0.669×` (CUDA D) and `0.754×` (CPU D), with `ratio_bound_certified = 0.999999167496`. | **PLAUSIBLY NEW** (empirical scale; needs SDP crossover & CUDA A follow-up) |

## 4. Gap Statement & Target Venue Type

Classical standardized maximin design theory (Dette 1997) and SDP/metaheuristic solvers (Duarte–Sagnol–Wong 2018; Chen et al. 2017; Masoudi–Holling–Wong 2017) assume exact local normalizers and exact arithmetic, and do not scale with certified duality-gap ratios to $m = 10^6$ discrete candidates. Safe screening in optimal design (Harman–Pronzato 2007; Pronzato 2013; Harman–Rosa 2019; Sagnol–Pronzato 2023) targets single-scenario or single-criterion Bayesian c/L (incl. A) formulations rather than multi-scenario standardized maximin D/A with enclosed local bounds. L07 bridges this gap by combining (i) enclosed-normalizer maximin certificates, (ii) safe multi-scenario D/A screening at positive gap, and (iii) outward IEEE-754 lazy scans and balanced-tree assembly bounds — demonstrating certified $10^{-6}$ maximin designs at $m = 10^6$ on CPU and GPU, while honestly reporting negative §308 deletion feasibility and slower CUDA A locals.

**Candidate target venue type:** Short computational-statistics / optimization letter (e.g., *Statistics & Probability Letters* or *Optimization Letters* style, no-mandatory-fee preference; no venue decision made).
