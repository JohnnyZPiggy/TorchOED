# L02 Literature and Novelty Audit

**Date:** 2026-12-24
**Scope:** Certified implicit differentiation for OED layers: restricted KKT derivatives, entropy-regularized D/A/I layers with $\tau \log m$ gap bounds, and matrix-free $D$-preconditioned CG adjoints with a-posteriori gradient-error stopping rules.

## 1. Search Log

| Database / Tool | Query | Date | Notes |
|---|---|---|---|
| Web search (`search_web`) | `"Blondel" "Efficient and Modular Implicit Differentiation" NeurIPS 2022 arXiv DOI` | 2026-12-24 | Resolved Blondel et al. (2022) |
| Web search (`search_web`) | `"OptNet" Amos Kolter ICML 2017 "Differentiable Convex Optimization Layers" Agrawal NeurIPS 2019 arXiv DOI` | 2026-12-24 | Resolved Amos & Kolter (2017), Agrawal et al. (2019) |
| Web search (`search_web`) | `"Differentiating Through a Cone Program" Agrawal 2019 arXiv DOI` | 2026-12-24 | Resolved Agrawal et al. (2019b) |
| Web search (`search_web`) | `"Gould" "Deep Declarative Networks" TPAMI 2021 DOI arXiv` | 2026-12-24 | Resolved Gould, Hartley & Campbell (2022) |
| Web search (`search_web`) | `"Hyperparameter optimization with approximate gradient" Pedregosa ICML 2016 "On the Iteration Complexity of Hypergradient Computation" Grazzi 2020 arXiv` | 2026-12-24 | Resolved Pedregosa (2016), Grazzi et al. (2020) |
| Web search (`search_web`) | `"Meta-Learning with Implicit Gradients" Rajeswaran NeurIPS 2019 arXiv DOI` | 2026-12-24 | Resolved Rajeswaran et al. (2019) |
| Web search (`search_web`) | `"Optimizing Millions of Hyperparameters by Implicit Differentiation" Lorraine Vicol Duvenaud AISTATS 2020 arXiv DOI` | 2026-12-24 | Resolved Lorraine, Vicol & Duvenaud (2020) |
| Web search (`search_web`) | `"Implicit differentiation of Lasso-type models for hyperparameter optimization" Bertrand ICML 2020 arXiv DOI` | 2026-12-24 | Resolved Bertrand et al. (2020) |
| Web search (`search_web`) | `"Bolte" "Nonsmooth implicit differentiation for machine-learning" NeurIPS 2021 arXiv DOI` | 2026-12-24 | Resolved Bolte et al. (2021) |
| Web search (`search_web`) | `"Huan" "Marzouk" "Simulation-based optimal Bayesian experimental design" JCP 2013 DOI` | 2026-12-24 | Resolved Huan & Marzouk (2013) |
| Web search (`search_web`) | `"differentiable" "optimal experimental design" OR "Bayesian experimental design" arXiv Foster` | 2026-12-24 | Resolved Foster et al. (2020), `arXiv:1911.00294`; Nesterov (2005) reused from `papers/L07/references.bib` |
| Web search (`search_web`) + Crossref API | `"Methods of conjugate gradients for solving linear systems" Hestenes Stiefel 1952 10.6028/jres.049.044` | 2026-12-28 UTC | Verified `https://doi.org/10.6028/jres.049.044` (J. Res. Nat. Bur. Standards 49(6), 409–436, 1952) |
| Web search (`search_web`) + Crossref API | `Saad "Iterative Methods for Sparse Linear Systems" 2nd ed SIAM 2003 10.1137/1.9780898718003` | 2026-12-28 UTC | Verified `https://doi.org/10.1137/1.9780898718003` (SIAM, 2nd ed., 2003) |
| Web search (`search_web`) + Crossref API | `"Analyzing inexact hypergradients for bilevel learning" "Ehrhardt" "Roberts" "2301.04764"` | 2026-12-28 UTC | Verified published version via Crossref: *IMA Journal of Applied Mathematics* 89(1), 254–278 (print 2024, online Nov 2023), DOI `10.1093/imamat/hxad035`, `arXiv:2301.04764` |

*Note:* zbMATH and MathSciNet were not accessible from this environment; all 18 external entries in `references.bib` were verified via publisher/Crossref/arXiv search results (Nesterov 2005 reused from `papers/L07/references.bib`).

## 2. Closest Prior Works (17 verified in this section; plus Eisenberger et al. 2022 in O2)

1. **Amos & Kolter (2017)** — *OptNet: Differentiable Optimization as a Layer in Neural Networks*, ICML 2017, `arXiv:1703.00443`.
   - *Contribution:* Differentiates through quadratic program KKT systems inside neural networks.
   - *Relation:* Canonical differentiable optimization layer; handles dense QPs, not the low-rank $G = D + UU^\top$ structure or certified stopping rules of **H1**/**H2**.

2. **Agrawal et al. (2019)** — *Differentiable Convex Optimization Layers*, NeurIPS 2019, `arXiv:1910.12430`.
   - *Contribution:* General disciplined convex programming layers (`cvxpylayers`) using canonicalized cone-program differentiation.
   - *Relation:* General baseline for **H1**; does not exploit OED's $q = p(p+1)/2$ symmetric-vectorization structure or $\tau \log m$ entropic bounds.

3. **Agrawal et al. (2019b)** — *Differentiating Through a Cone Program*, J. Appl. Numer. Optim. 1(2), 107–115, `arXiv:1904.09043`.
   - *Contribution:* Implicit differentiation of conic program residual maps via LSQR/matrix-free linear solves.
   - *Relation:* Closest generic matrix-free adjoint precursor to **H2**; lacks the OED-specific spectral bound $K = 1 + \min(\sum_i w_i d_i^2, \max_i d_i)/\tau$ and explicit gradient-error certificate.

4. **Gould, Hartley & Campbell (2022)** — *Deep Declarative Networks*, IEEE TPAMI 44(8), 3988–4004, DOI `10.1109/TPAMI.2021.3059462`, `arXiv:1909.04866`.
   - *Contribution:* Unifies implicitly defined optimization layers via the implicit function theorem for equality- and inequality-constrained problems.
   - *Relation:* General framework for **H1**; no OED-specific support certificates or adjoint stopping rules.

5. **Blondel et al. (2022)** — *Efficient and Modular Implicit Differentiation*, NeurIPS 2022, DOI `10.52202/068431-0378`, `arXiv:2105.15183`.
   - *Contribution:* Modular JAXopt implicit differentiation of fixed points and KKT conditions via autodiff, including a Jacobian-precision bound showing the Jacobian error is bounded by the solution error.
   - *Relation:* Closest modern software/methodology reference for **H1**; bounds Jacobian error via solution error rather than providing an OED-specific a-posteriori feature-gradient error certificate for matrix-free CG residuals.

6. **Pedregosa (2016)** — *Hyperparameter Optimization with Approximate Gradient*, ICML 2016, `arXiv:1602.02355`.
   - *Contribution:* Proves convergence of bilevel optimization using approximate hypergradients with summable errors.
   - *Relation:* Direct motivation for **H2**'s stopping tolerance on adjoint error; does not derive OED-specific spectral or tangent-coercivity bounds.

7. **Rajeswaran et al. (2019)** — *Meta-Learning with Implicit Gradients*, NeurIPS 2019, `arXiv:1909.04630`.
   - *Contribution:* Applies implicit differentiation with conjugate-gradient solves (iMAML) to meta-learning without unrolling.
   - *Relation:* Uses CG for implicit gradients; no certified a-posteriori gradient-error stopping rule or low-rank preconditioner analysis.

8. **Lorraine, Vicol & Duvenaud (2020)** — *Optimizing Millions of Hyperparameters by Implicit Differentiation*, AISTATS 2020, `arXiv:1911.02590`.
   - *Contribution:* Scalable Neumann-series approximation to the inverse Hessian for implicit differentiation.
   - *Relation:* Contrasts with **H2**: Neumann approximations trade accuracy for speed without a certified stopping bound, whereas §251 uses preconditioned CG with recomputed residual bounds.

9. **Bertrand et al. (2020)** — *Implicit Differentiation of Lasso-Type Models for Hyperparameter Optimization*, ICML 2020, PMLR 119:810–821, `arXiv:2002.08943`.
   - *Contribution:* Support-restricted implicit differentiation exploiting sparsity of Lasso solutions.
   - *Relation:* Direct structural analogue to **H1**'s restricted KKT system (§248, §252) on the design support $S$.

10. **Grazzi et al. (2020)** — *On the Iteration Complexity of Hypergradient Computation*, ICML 2020, `arXiv:2006.16218`.
    - *Contribution:* Non-asymptotic iteration complexity bounds comparing ITD and AID (including AID-CG) for contractive fixed-point lower levels.
    - *Relation:* Closest theoretical hypergradient-error paper to **H2**; §251 replaces generic contraction bounds with exact spectral bounds for $D^{-1/2}(D + UU^\top)D^{-1/2}$ and an a-posteriori feature-gradient bound.

11. **Bolte et al. (2021)** — *Nonsmooth Implicit Differentiation for Machine Learning and Optimization*, NeurIPS 2021, 34:13537–13549, `arXiv:2106.04350`.
    - *Contribution:* Conservative-Jacobian framework extending implicit differentiation to nonsmooth optimization mappings.
    - *Relation:* Complements **H1** at degenerate optima where smooth IFT fails (see L01).

12. **Huan & Marzouk (2013)** — *Simulation-based optimal Bayesian experimental design for nonlinear systems*, J. Comput. Phys. 232, 288–317, DOI `10.1016/j.jcp.2012.08.013`, `arXiv:1108.4146`.
    - *Contribution:* Gradient-based simulation-driven Bayesian OED using Monte Carlo expected information gain and polynomial chaos surrogates.
    - *Relation:* Representative differentiable-OED application area; does not differentiate exact/entropic finite-candidate optimal-design layers.

13. **Foster, Jankowiak, O'Meara, Teh & Rainforth (2020)** — *A Unified Stochastic Gradient Approach to Designing Bayesian-Optimal Experiments*, AISTATS 2020, `arXiv:1911.00294`.
    - *Contribution:* Single-loop differentiable stochastic-gradient optimization of variational expected-information-gain bounds for Bayesian optimal experimental design.
    - *Relation:* Second differentiable-OED reference; optimizes continuous design parameters via variational EIG rather than differentiating exact/entropic finite-candidate D/A/I information-matrix layers.

14. **Nesterov (2005)** — *Smooth minimization of non-smooth functions*, Math. Program. 103, 127–152, DOI `10.1007/s10107-004-0552-5`.
    - *Contribution:* Standard entropy-smoothing framework establishing the $\tau \log m$ approximation bound over the simplex.
    - *Relation:* Directly accounts for the $\tau \log m$ entropic gap bound component of **H1** (§249), which is **known**.

15. **Hestenes & Stiefel (1952)** — *Methods of conjugate gradients for solving linear systems*, J. Res. Nat. Bur. Standards 49(6), 409–436, DOI `10.6028/jres.049.044`.
    - *Contribution:* Introduces the conjugate gradient method and establishes exact-arithmetic finite termination in at most as many iterations as the operator has distinct eigenvalues.
    - *Relation:* Together with the elementary fact that an identity-plus-rank-$q$ operator has at most $q+1$ distinct eigenvalues, this makes the $\le \min(m, q+1)$ CG finite-termination count in **H2** (§251) **classical up to specialisation** (stated, not claimed).

16. **Saad (2003)** — *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, DOI `10.1137/1.9780898718003`.
    - *Contribution:* Standard reference on Krylov subspace methods, including CG convergence bounds via the spectrum and condition number $\kappa$ and finite termination by distinct-eigenvalue count.
    - *Relation:* Accounts for the generic spectral / $\kappa$ CG convergence machinery in **H2** (§251); L02's plausibly distinct content is the OED-specific spectrum bound $K$ and explicit feature-gradient transfer constant in $E_{\text{grad}}$.

17. **Ehrhardt & Roberts (2024)** — *Analyzing inexact hypergradients for bilevel learning*, IMA J. Appl. Math. 89(1), 254–278, DOI `10.1093/imamat/hxad035`, `arXiv:2301.04764` (published online Nov 2023, print 2024; verified via Crossref API).
    - *Contribution:* Derives general computable residual-based a-posteriori hypergradient error bounds for bilevel learning, including approximate lower-level solves.
    - *Relation:* Closest prior work on residual-based a-posteriori hypergradient stopping; L02 claims no priority on residual-based stopping, narrowing its plausibly distinct content to the OED-specific spectrum bound $K$ (§251(a)) and the explicit feature-gradient transfer constant in $E_{\text{grad}}$ (§251(b)).

## 3. Claim-by-Claim Verdict Table

| Claim | Closest Prior Work | Precise Difference | Verdict |
|---|---|---|---|
| **H1:** Implicit derivatives for D/A/I design layers (§248, §249, §252, §255) | Amos & Kolter (2017); Agrawal et al. (2019); Bertrand et al. (2020); Blondel et al. (2022); Nesterov (2005) | Implicit differentiation of KKT systems, entropy-regularized problems, and the $\tau \log m$ entropic smoothing bound (Nesterov 2005) are **known**; §248 belongs to L01 and §252(c) adapts L01's corrected pattern (§248(e)) without novelty claim. | **PARTIAL** (supporting formulations only; generic IFT/Woodbury and $\tau \log m$ bound KNOWN) |
| **H2:** Matrix-free CG adjoint with OED spectrum bound $K$ and feature-gradient transfer constant in $E_{\text{grad}}$ (§251) | Ehrhardt & Roberts (2024); Hestenes & Stiefel (1952); Saad (2003); Grazzi et al. (2020); Pedregosa (2016); Agrawal et al. (2019b) | AID-CG and residual-based a-posteriori hypergradient bounds (Ehrhardt & Roberts 2024) are **known**, and the exact-arithmetic finite-termination count ($\le \min(m, q+1)$ iterations) is **classical up to specialisation** (Hestenes & Stiefel 1952; Saad 2003). L02 claims no priority on residual-based stopping; the plausibly distinct content is the OED-specific spectrum bound $K = 1 + \min(\sum_i w_i d_i^2, \max_i d_i)/\tau$ (§251(a)) and the explicit feature-gradient transfer constant in $E_{\text{grad}}$ (§251(b)), stated as plausible, not an established exhaustive novelty. | **PARTIAL** (residual-based stopping & AID-CG KNOWN; $\le \min(m, q+1)$ CLASSICAL UP TO SPECIALISATION; OED spectrum bound $K$ & $E_{\text{grad}}$ transfer constant PLAUSIBLY DISTINCT) |

## 4. Gap Statement

General differentiable optimization frameworks (Amos & Kolter 2017; Agrawal et al. 2019; Gould et al. 2022; Blondel et al. 2022) and hypergradient analyses (Pedregosa 2016; Grazzi et al. 2020) provide modular implicit differentiation and asymptotic/contraction error bounds, but do not exploit the low-rank $q = p(p+1)/2$ structure of finite-candidate D/A/I optimal design layers. L02 specializes both the forward regularization gap ($\tau \log m$) and the backward adjoint: a Woodbury solve for moderate $q$ and a matrix-free $D$-preconditioned CG adjoint (§251) equipped with an exact-arithmetic spectral iteration bound and a computable a-posteriori feature-gradient error stopping rule.

## Overlap with L01 (#2399)

**Audit date:** 2026-12-28 UTC · **Evidence cutoff:** `main` at `1665085a` · **Reference:** `papers/L01/AUDIT.md` (H1–H6, merged in #2412).

### O1. Claim-by-claim overlap table

| L02 gate § | L01 claim (`papers/L01/AUDIT.md` H1–H6) | Relation | Disposition |
|---|---|---|---|
| **§248** (unregularized D-optimal KKT derivative, kinks, finite-gap support certificate) | **H1** (§248(c)), **H6** (§248(b)) | `same` | Assigned to **L01**; removed from L02's claimed contributions. L02 may only *use* (cite) L01's statement as an unregularized baseline. |
| **§249** (entropy-regularized D-optimal layer, $\tau \log m$ gap bound, smooth Woodbury adjoint) | None (H1–H6 concern unregularized D-optimal designs) | `disjoint` | Retained in L02 (citing Nesterov 2005 for generic $\tau \log m$ smoothing and L01 for the $\tau \to 0$ baseline). |
| **§251** (matrix-free $D$-preconditioned CG adjoint, explicit OED spectrum bound $K$, computable $E_{\text{grad}}$ stopping rule; $\le \min(m, q+1)$ finite-termination count stated as classical up to specialisation) | None | `disjoint` | Retained in L02 as the primary distinct theoretical/algorithmic contribution ($K$ and $E_{\text{grad}}$). |
| **§252** (unregularized A/I-optimal differentiable layers with support/uniqueness certificate) | **H1** (§248(c) support-certificate pattern) | `uses` | Retained in L02 for linear A/I criteria; explicitly cites L01's §248(c) D-optimal certificate and does not re-claim §248. |
| **§255** (entropy-regularized A/I-optimal layers, $\tau \log m$ gap bound, smooth adjoint) | None | `disjoint` | Retained in L02 (citing Nesterov 2005 for generic entropic smoothing). |

No claim in L02 is shared with L01's distinct claims (H1 §248(c), H3 §275(a)).

### O2. Closest generic frameworks (verified 2026-12-28 UTC on arXiv)

| Query / Record | Verified URL | Date (UTC) | §251 spectrum bound $K$? | $\le \min(m, q+1)$ distinct eigenvalues? | A-posteriori $E_{\text{grad}}$ stopping rule? |
|---|---|---|---|---|---|
| **Blondel et al. (2022)**, *Efficient and Modular Implicit Differentiation* (NeurIPS 2022, `arXiv:2105.15183`) | `https://arxiv.org/abs/2105.15183` | 2026-12-28 | No (generic fixed-point / KKT Jacobian-precision bound via solution error) | No | No |
| **Agrawal et al. (2019)**, *Differentiable Convex Optimization Layers* (NeurIPS 2019, `arXiv:1910.12430`) | `https://arxiv.org/abs/1910.12430` | 2026-12-28 | No (canonicalized cone-program differentiation via LSQR) | No | No |
| **Amos & Kolter (2017)**, *OptNet: Differentiable Optimization as a Layer in Neural Networks* (ICML 2017, `arXiv:1703.00443`) | `https://arxiv.org/abs/1703.00443` | 2026-12-28 | No (dense QP KKT factorization) | No | No |
| **Eisenberger et al. (2022)**, *A Unified Framework for Implicit Sinkhorn Differentiation* (CVPR 2022, `arXiv:2205.06688`; query: `"implicit differentiation" "entropy-regularized" OR "entropic" OR "Sinkhorn" OR "softmax" fixed point arXiv DOI`) | `https://arxiv.org/abs/2205.06688` | 2026-12-28 | No (implicit differentiation of entropy-regularized Sinkhorn/OT fixed points via linear solves) | No | No |

### O3. Distinctness decision line

**Decision: `NARROW`** — Dropping §248 (assigned to L01), claiming neither generic implicit-function-theorem differentiation, Nesterov's $\tau \log m$ smoothing bound, nor residual-based a-posteriori stopping (Ehrhardt & Roberts 2024) as new, and classifying the CG finite-termination count ($\le \min(m, q+1)$ iterations) as `classical up to specialisation` (Hestenes & Stiefel 1952; Saad 2003; stated, not claimed), L02's plausibly distinct content is the OED-specific spectrum bound $K = 1 + \min(\sum_i w_i d_i^2, \max_i d_i)/\tau$ (§251(a)) and the explicit feature-gradient transfer constant in $E_{\text{grad}}$ (§251(b)) (stated as plausible, not an established exhaustive novelty), with the §249/§252/§255 layers as supporting formulations.

## Venue reassessment 2026-12

**Date:** 2026-12-31 UTC · **Freeze:** M6 revision `59a7fccf` (#2437); prior AML `NEEDS_SCIENTIST` decision (`229a957c`, #2451) preserved and not overridden.

### 1. Focus statement
L02's plausibly distinct mathematical content consists solely of two OED-specific linear-algebra bounds in §251:
- the spectral upper bound $K = 1 + \min(\sum_i w_i d_i^2, \max_i d_i)/\tau$ for the $D$-preconditioned entropic D-optimal adjoint operator (§251(a)), and
- the explicit fixed-forward feature-gradient transfer bound $E_{\text{grad}}$ (§251(b)), strictly scoped by §251(e) as a **recomputed-residual numerical stopping indicator** in float64 (based on the exact-arithmetic $c = 0$ identity), **not** an outward-rounded or machine-certified enclosure of solve, forward, or rounding error.

Compared with **Ehrhardt & Roberts (2024)** (*IMA J. Appl. Math.* 89(1), 254–278), L02 claims no priority on residual-based a-posteriori hypergradient stopping and specializes their general setting to the finite-candidate entropic D-optimal adjoint. Compared with **L01**, §248 (unregularized D-optimal KKT derivative and support certificate) belongs to L01, and §252 adapts L01's corrected §248(c)/(e) pattern without a novelty claim; §249/§255 entropic smoothing relies on Nesterov (2005), and the $\le \min(m, q+1)$ CG finite-termination count is classical up to specialisation (Hestenes & Stiefel 1952; Saad 2003). L02 makes **no speed-up claim** — frozen CPU benchmarks (`reports/p12-cg-adjoint/summary.md`, $p \le 30$) show matrix-free CG is **10.0×–26.1× slower** than Woodbury — and **no unconditional floating-point certificate claim**.

### 2. Venue evaluation (verified 2026-12-31 UTC)

| Criterion | (a) *Journal of Computational and Applied Mathematics* (Elsevier; specialist fallback) | (b) *Optimization Letters* (Springer; short-format alternative) |
|---|---|---|
| **Official URL & check date** | `https://www.sciencedirect.com/journal/journal-of-computational-and-applied-mathematics` (checked 2026-12-31 UTC) | `https://link.springer.com/journal/11590` (checked 2026-12-31 UTC); chosen over AML as a short-format optimization/algorithms letter venue without AML's 6-page cap or differential-equations focus |
| **Scope fit** | **Weak on current evidence.** Requires original papers of high scientific value where computational efficiency is rigorously proved and illustrated via nontrivial numerical examples; minor variants without significant new computational properties are out of scope. Current $p \le 30$ evidence shows CG is 10.0×–26.1× slower than Woodbury. | **Weak on current evidence.** Rapid publication of concise, high-impact short communications in optimization theory, algorithms, and computational studies; requires originality and high significance. Two elementary §251 constants plus a negative $p \le 30$ timing result do not meet the significance bar. |
| **Length** | Full-length research articles; abstract ≤ 250 words (`https://www.sciencedirect.com/journal/journal-of-computational-and-applied-mathematics`, 2026-12-31 UTC). Current M6 draft (~10–12 pp) is short for a full JCAM article without deeper theory or computational payoff. | Concise short communications (~10–15 journal pages max, `https://link.springer.com/journal/11590`, 2026-12-31 UTC). Draft length fits the format. |
| **AI-use policy** | Elsevier Generative AI Policy (`https://www.elsevier.com/about/policies/generative-ai-policies-for-journals`, checked 2026-12-31 UTC): AI cannot be listed as an author; human authors retain full accountability; mandatory disclosure statement required for AI-assisted writing/structuring. | Springer Nature AI Policy (`https://www.springer.com/gp/editorial-policies/artificial-intelligence--ai-`, checked 2026-12-31 UTC): AI cannot be listed as an author; human accountability required; substantive generative use must be disclosed (assistive copy-editing exempt). |
| **Preprint policy** | Elsevier Article Sharing Policy (`https://www.elsevier.com/about/policies/sharing`, checked 2026-12-31 UTC): preprints may be posted anywhere/anytime (e.g., arXiv), not considered prior publication; link published DOI upon acceptance. | Springer Nature Self-Archiving / Preprint Policy (`https://www.springer.com/gp/open-access/publication-policies/self-archiving-policy`, checked 2026-12-31 UTC): preprints permitted before or during review, not prior publication; disclose server/DOI on submission and link published DOI upon publication. |
| **No-mandatory-APC route** | Hybrid journal; traditional subscription publication carries no mandatory APC (no OA fee figure quoted; checked 2026-12-31 UTC). | Hybrid journal; traditional subscription publication carries no mandatory APC (no OA fee figure quoted; checked 2026-12-31 UTC). |

### 3. Decision and disposition
- **Decision: `NEEDS_SCIENTIST`** (prior AML `NEEDS_SCIENTIST` decision #2451 preserved; neither JCAM nor *Optimization Letters* is defensible on current frozen evidence without overstating significance; `papers/L02/main.tex` preserved unchanged).
- **Exact scientific gap:** (1) narrow theoretical distinctness — only the 4-line spectral constant $K$ (§251(a)) and the fixed-forward transfer constant in $E_{\text{grad}}$ (§251(b)/(e), float64 numerical stopping indicator only), specializing Ehrhardt & Roberts (2024); and (2) no demonstrated regime of computational advantage — all frozen experiments ($p \le 30$) show matrix-free CG is 10.0×–26.1× slower than direct Woodbury, leaving JCAM's nontrivial computational-efficiency requirement and *Optimization Letters*' significance bar unmet.
- **One bounded future research option (not started):** a single bounded large-$p$ crossover study ($p \in \{60, 100, 150\}$, $q = p(p+1)/2 \in \{1830, 5050, 11325\}$) comparing matrix-free $D$-preconditioned CG with $E_{\text{grad}}$ stopping against $O(q^3)$ Woodbury to test whether a genuine wall-clock/memory crossover exists where the matrix-free adjoint is practically decisive (or, if none appears, confirming L02 should remain an internal technical draft or be merged into a broader differentiable-OED paper).
