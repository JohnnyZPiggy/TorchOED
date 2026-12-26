# L11 Literature and Novelty Audit

**Date:** 2026-12-23 (scope and claims updated 2026-12-26 for M6 revision #2391)
**Scope:** Achieved information ratio $r = I(n_L)/I^*$ (regret $1 - r$) of the Kolchinsky–Tracey pairwise Bhattacharyya surrogate $L_\pi(n)$ under skewed priors, nonuniform-prior ratio guarantees (§296), and computable small-dimension certification (§326–§331) on frozen $K=2$ and $K=3$ linear-Gaussian maps. The companion two-stage adaptive causal graph discrimination line (§300/§309/§318/§320) is deferred and is not part of this manuscript.

## 1. Search Log

| Database / Tool | Query | Date | Notes |
|---|---|---|---|
| Web search (`search_web`) | `Chernoff 1959 "Sequential design of experiments" Annals of Mathematical Statistics DOI` | 2026-12-23 | Resolved Chernoff (1959) |
| Web search (`search_web`) | `Naghshvar Javidi 2013 "Active sequential hypothesis testing" Annals of Statistics DOI` | 2026-12-23 | Resolved Naghshvar & Javidi (2013) |
| Web search (`search_web`) | `Nitinawarat Atia Veeravalli 2013 "Controlled sensing for multihypothesis testing" IEEE TAC DOI` | 2026-12-23 | Resolved Nitinawarat, Atia & Veeravalli (2013) |
| Web search (`search_web`) | `Foster Jankowiak Bingham Horsfall Teh Rainforth 2019 "Variational Bayesian Optimal Experimental Design" arXiv` | 2026-12-23 | Resolved Foster et al. (2019) |
| Web search (`search_web`) | `Kleinegesse Gutmann 2020 "Bayesian Experimental Design for Implicit Models by Mutual Information Neural Estimation" arXiv` | 2026-12-23 | Resolved Kleinegesse & Gutmann (2020) |
| Web search (`search_web`) | `Chaloner Verdinelli 1995 "Bayesian experimental design: A review" Statistical Science DOI` | 2026-12-23 | Resolved Chaloner & Verdinelli (1995) |
| Web search (`search_web`) | `Rainforth Foster Ivanova Bickford Smith 2024 "Modern Bayesian Experimental Design" Statistical Science DOI OR arXiv` | 2026-12-23 | Resolved Rainforth et al. (2024) |
| Web search (`search_web`) | `Hauser Buhlmann 2014 "Two optimal strategies for active learning of causal models" DOI OR arXiv` | 2026-12-23 | Resolved Hauser & Bühlmann (2014) |
| Web search (`search_web`) | `Agrawal Squires Yang Shanmugam Uhler 2019 "ABCD-Strategy" causal experimental design arXiv` | 2026-12-23 | Resolved Agrawal et al. (2019) |
| Web search (`search_web`) | `Kolchinsky Tracey 2017 "Estimating Mixture Entropy with Pairwise Distances" Entropy DOI OR arXiv` | 2026-12-23 | Resolved Kolchinsky & Tracey (2017) |
| Web search (`search_web`) | `Poole Ozair van den Oord Alemi Tucker 2019 "On Variational Bounds of Mutual Information" arXiv` | 2026-12-23 | Resolved Poole et al. (2019) |
| Web search (`search_web`) | `Kailath 1967 "The divergence and Bhattacharyya distance measures in signal selection" IEEE DOI` | 2026-12-23 | Resolved Kailath (1967) |
| arXiv API (`export.arxiv.org`) | `all:"active hypothesis testing" AND all:Chernoff` | 2026-12-23 | Resolved Kartik, Nayyar & Mitra (2019) |
| arXiv API (`export.arxiv.org`) | `all:"causal discovery" AND all:"experimental design" AND all:Bayesian` | 2026-12-23 | Resolved Tigas et al. (2022) |
| arXiv API (`export.arxiv.org`) | `all:Bhattacharyya AND all:"experimental design" AND all:regret` | 2026-12-23 | Zero matching preprints |

*Note:* zbMATH and MathSciNet were not accessible from this environment. Crossref API returned HTTP 429 rate-limit from this host earlier in the session; all metadata below was verified via publisher/repository search pages or the arXiv API.

## 2. Closest Prior Works (14 verified)

1. **Chernoff (1959)** — *Sequential Design of Experiments*, Ann. Math. Statist. 30(3), 755–770, DOI `10.1214/aoms/1177706205`.
   - *Contribution:* Introduces asymptotically optimal sequential hypothesis testing via max-min KL divergence rates (Chernoff rule).
   - *Assumptions:* Asymptotic regime (error $\to 0$), finite hypotheses, sequential adaptive sampling.
   - *Relation:* Asymptotic rate ancestor of **H2** (§286/§300); ignores finite-$n$ skewed-prior surrogate regret (**H1**) and shared posterior weight uncertainty (**H3**).

2. **Naghshvar & Javidi (2013)** — *Active sequential hypothesis testing*, Ann. Statist. 41(6), 2703–2738, DOI `10.1214/13-AOS1144`.
   - *Contribution:* Derives lower and upper bounds on total cost and proposes asymptotically optimal heuristic policies for active sequential multihypothesis testing.
   - *Assumptions:* Known discrete/finite hypotheses without continuous nuisance weights; sequential stopping.
   - *Relation:* Close to **H2/H3**; does not analyze Bhattacharyya-surrogate regret ratio collapse as prior $p \to 0$ (**H1**) or shared-weight posterior DAG discrimination.

3. **Nitinawarat, Atia & Veeravalli (2013)** — *Controlled sensing for multihypothesis testing*, IEEE Trans. Autom. Control 58(10), 2451–2464, DOI `10.1109/TAC.2013.2261188`.
   - *Contribution:* Derives Chernoff-type asymptotic error-exponent optimal allocation rules for controlled sensing across multiple hypotheses.
   - *Assumptions:* Known hypothesis distributions, asymptotic sample size $N \to \infty$.
   - *Relation:* Background for rate-optimal allocation (**H2**); does not treat finite-$n$ unknown-weight posteriors or posterior-mass regret.

4. **Kartik, Nayyar & Mitra (2019)** — *Active Hypothesis Testing: Beyond Chernoff-Stein*, `arXiv:1901.06795`.
   - *Contribution:* Analyzes active hypothesis testing beyond classical Chernoff-Stein exponents, highlighting finite-horizon and adaptive-policy gaps.
   - *Assumptions:* Simple hypotheses with known likelihoods.
   - *Relation:* Related motivation to **H1/H3**; does not prove the skewed-prior Bhattacharyya regret-ratio infimum-zero theorem or handle unknown DAG edge weights.

5. **Kailath (1967)** — *The Divergence and Bhattacharyya Distance Measures in Signal Selection*, IEEE Trans. Commun. Technol. 15(1), 52–60, DOI `10.1109/TCOM.1967.1089532`.
   - *Contribution:* Classic analysis comparing KL divergence and Bhattacharyya distance for signal selection and error-probability bounding.
   - *Assumptions:* Two-class Gaussian/signal detection with known parameters.
   - *Relation:* Classical surrogate source for **H1**; does not quantify worst-case ratio $I(n_L)/I^*$ under skewed priors or provide computable certificates.

6. **Kolchinsky & Tracey (2017)** — *Estimating Mixture Entropy with Pairwise Distances*, Entropy 19(7), 361, DOI `10.3390/e19070361` (`arXiv:1706.02419`).
   - *Contribution:* Derives pairwise-KL and Chernoff-based upper/lower bounds on mixture entropy (and hence mutual information).
   - *Assumptions:* Mixture of known component densities with fixed mixing weights.
   - *Relation:* Directly cited in **H2** (§305 (b)) as the pairwise-KL upper bound $I(n) \le F(n)$; L11 wraps it inside a concave-relaxation allocation certificate and maps its tightness under skewed priors.

7. **Poole, Ozair, van den Oord, Alemi & Tucker (2019)** — *On Variational Bounds of Mutual Information*, `arXiv:1905.06922`.
   - *Contribution:* Catalogs bias–variance trade-offs and looseness of variational upper/lower bounds on mutual information.
   - *Assumptions:* Continuous representation-learning densities; sample-based neural estimators.
   - *Relation:* Related conceptually to **H1** (loose MI bounds), but does not prove exact optimal-design regret collapse for discrete allocations.

8. **Chaloner & Verdinelli (1995)** — *Bayesian experimental design: A review*, Statistical Science 10(3), 273–304, DOI `10.1214/ss/1177009939`.
   - *Contribution:* Foundational review of Bayesian experimental design, connecting decision-theoretic Bayes risk, Shannon information, and linear/nonlinear models.
   - *Assumptions:* General Bayesian utility framework.
   - *Relation:* Context for **H1–H3**; frames exact utility vs information surrogates without skewed-prior regret certificates or DAG two-stage policies.

9. **Foster, Jankowiak, Bingham, Horsfall, Teh, Rainforth & Goodman (2019)** — *Variational Bayesian Optimal Experimental Design*, NeurIPS 2019, `arXiv:1903.05480`.
   - *Contribution:* Introduces amortized variational lower bounds on expected information gain (EIG) for BOED.
   - *Assumptions:* Continuous/differentiable likelihoods, neural variational families.
   - *Relation:* Contrasts with **H1/H2**: maximizes variational EIG surrogates without certifying the decision regret incurred when the bound is loose under skewed priors.

10. **Kleinegesse & Gutmann (2020)** — *Bayesian Experimental Design for Implicit Models by Mutual Information Neural Estimation*, ICML 2020, PMLR 119, `arXiv:2002.08129`.
    - *Contribution:* Uses neural MI lower-bound estimation (MINEBED) to optimize designs for implicit simulator models.
    - *Assumptions:* Implicit likelihoods with simulation access; no exact finite-$n$ error certificate.
    - *Relation:* Contrasts with **H1–H3**; optimizes a loose MI lower bound without analyzing decision-regret ratio against exact Bayes risk.

11. **Rainforth, Foster, Ivanova & Bickford Smith (2024)** — *Modern Bayesian Experimental Design*, Statistical Science, DOI `10.1214/23-STS915` (`arXiv:2302.14545`).
    - *Contribution:* Comprehensive survey of modern computational BOED, variational EIG estimation, and policy-based sequential design.
    - *Assumptions:* Survey of continuous/implicit BOED pipelines.
    - *Relation:* Positioning reference for **H1–H3**; documents EIG surrogate popularity but does not cover §298 skewed-prior regret-ratio collapse or §309 shared-weight DAG bounds.

12. **Hauser & Bühlmann (2014)** — *Two optimal strategies for active learning of causal models from interventional data*, Int. J. Approx. Reason. 55(4), 926–939, DOI `10.1016/j.ijar.2013.11.007` (`arXiv:1205.4174`).
    - *Contribution:* Graph-theoretic optimal single-vertex intervention selection for orienting edges in Markov equivalence classes.
    - *Assumptions:* Exact infinite-sample conditional independence oracle (no finite-$n$ parameter posterior or noise).
    - *Relation:* Causal-design baseline for **H2/H3**; L11 studies finite-$n$ noisy Gaussian/tanh SCMs with unknown edge weights and skewed priors.

13. **Agrawal, Squires, Yang, Shanmugam & Uhler (2019)** — *ABCD-Strategy: Budgeted Experimental Design for Targeted Causal Structure Discovery*, AISTATS 2019, PMLR 89:3400–3409, `arXiv:1902.10347`.
    - *Contribution:* Uses Bayesian experimental design and submodular mutual-information approximations to select budgeted causal interventions.
    - *Assumptions:* Submodular MI surrogate over DAG posterior particles.
    - *Relation:* Closest causal-BOED baseline to **H2/H3**; optimizes approximate MI rather than posterior-robust KL rate (§300) or direct expected posterior mass.

14. **Tigas, Annadani, Jesson et al. (2022)** — *Interventions, Where and How? Experimental Design for Causal Models at Scale*, `arXiv:2203.02016`.
    - *Contribution:* Scales Bayesian causal experimental design using variational EIG estimation for continuous/nonlinear structural causal models.
    - *Assumptions:* Variational MI surrogate, neural SCM posterior approximation.
    - *Relation:* Modern causal-BOED context for **H2/H3**; no exact computable regret certificate under skewed priors and no shared-weight joint Bhattacharyya error bound.

## 3. Claim-by-Claim Verdict Table (revised M6 scope, R1–R10)

| Claim | Closest Prior Work | Precise Difference | Verdict |
|---|---|---|---|
| **C1 (Impossibility, §298):** Infimum-zero achieved information ratio $r \to 0$ as $p \to 0$ along a varying $K=2$ Gaussian sequence, distinct from the fixed-family limit $0.0954427$ (§290(a)) | Kailath (1967); Poole et al. (2019); Foster et al. (2019) | Looseness of MI/Bhattacharyya bounds is qualitatively known. The explicit §298 proof that $\inf r = 0$ along $(1/(2k), k)$ with $p = e^{-k^2}$ (for both integer and real Gamma-experiment allocations §295), contrasted with the positive fixed-family limit $0.0954427$, is not in the audited works. | **PARTIAL** (bound looseness KNOWN; §298 infimum-zero theorem PLAUSIBLY NEW) |
| **C2 (Ratio guarantees, §296):** Complementary upper bound $U_\pi(n)$, nonuniform-prior ratio guarantee $c(K,\pi_{\min}) \sim 1/(2\log(1/\pi_{\min}))$, and a-posteriori certificate $L_\pi(n)/U_{\max}$ | Kolchinsky & Tracey (2017); Chernoff (1959) | Both $L_\pi(n) \le I(n)$ (Chernoff $\alpha=1/2$) and $F(n) \ge I(n)$ (pairwise KL) are **claimed by Kolchinsky & Tracey (2017)** and explicitly disclaimed here (R1). The contribution is the complementary upper bound $U_\pi(n)$, the ratio guarantee $c(K,\pi_{\min})$, and the concave-relaxation global upper bound $U^*$ (§305). | **PARTIAL** ($L_\pi, F$ KNOWN / attributed to Kolchinsky & Tracey 2017; ratio guarantees & $U^*$ PLAUSIBLY NEW) |
| **C3–C4 (Certification & maps, §326–§331):** Enumeration ratio $\rho_{\mathrm{cert}}$ (repaired Thm 2(d)), adaptive cell and Gamma-reduced box enclosures on 600 frozen $K=3$ cells (float64 measurements; §330 wins conditional on $8\times 8$ Gauss–Legendre moments; non-§330 min $0.546528$, med $0.995784$) | Kolchinsky & Tracey (2017); Foster et al. (2019); Rainforth et al. (2024) | Prior BOED optimizes surrogates without finite-$N$ achieved-information-ratio certificates. Combining reference/pairwise bounds (§326), second-order/relative/crossing-safe enclosures (§328–§330), and Gamma reduction (§331) yields tight float64 ratio bounds while documenting negative results ($D \ge 4$ floor, §305 P3 MISS, §330 P4 FAIL). | **PLAUSIBLY NEW** (bounded to $D \in \{1,2,4,8\}$, float64 measurement, §330 conditional on quadrature moments) |

## 4. Gap Statement & Target Venue Type

Bayesian experimental design (Foster et al. 2019; Kleinegesse & Gutmann 2020; Rainforth et al. 2024) relies on information surrogates—including the pairwise Bhattacharyya and KL bounds of Kolchinsky & Tracey (2017)—without certifying the resulting achieved information ratio $r = I(n_L)/I^*$ under skewed priors. Conversely, Chernoff-type active hypothesis testing (Chernoff 1959; Naghshvar & Javidi 2013) studies asymptotic regimes. L11 supplies an exact infimum-zero theorem for the Bhattacharyya surrogate along a varying $K=2$ Gaussian sequence (§298, distinguished from the fixed-family limit), nonuniform-prior ratio guarantees (§296, §305), and computable small-dimension enclosures (§326–§331) on frozen $K=2$ and $K=3$ maps—keeping all negative results ($D \ge 4$ floor, §305 P3 MISS, §330 P4 FAIL) and deferring the companion causal line.

**Candidate target venue type:** Short statistics / machine-learning letter or workshop-to-journal short paper (no-mandatory-fee preference; no venue decision made).
