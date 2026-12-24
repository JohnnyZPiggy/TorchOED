# L15 Literature and Novelty Audit

**Date:** 2026-12-24
**Scope:** Task-aware information-optimal data selection: prediction-oriented experimental design (I-/V-/c-optimality and equivalence theory), Fisher-embedding active learning, gradient-matching/bilevel coresets, and influence-based targeted selection. Failure-regime literature for `logdet`/`diversity` is already audited in [`papers/L14/AUDIT.md`](../L14/AUDIT.md) and is not duplicated here.

## 1. Search Log

| Database / Tool | Query | Date | Notes |
|---|---|---|---|
| Crossref API / `doi.org` | `https://api.crossref.org/works/10.1137/1.9780898719109` | 2026-12-24 | Resolved *Optimal Design of Experiments* (SIAM); `doi.org` returned HTTP 302 to `https://epubs.siam.org/doi/book/10.1137/1.9780898719109` (publisher HEAD returned HTTP 403) |
| Crossref API / `doi.org` | `https://api.crossref.org/works/10.1093/oso/9780199296590.001.0001` | 2026-12-24 | Resolved *Optimum Experimental Designs, with SAS* (OUP); `doi.org` returned HTTP 302 to `https://academic.oup.com/book/52852` (publisher HEAD returned HTTP 403) |
| arXiv / PMLR / Project Euclid via `search_web` | `"The Equivalence of Two Extremum Problems" Kiefer Wolfowitz 1960 DOI pages` | 2026-12-24 | Resolved Kiefer & Wolfowitz (1960) |
| arXiv / PMLR / Project Euclid via `search_web` | `"General Equivalence Theory for Optimum Designs" Kiefer 1974 Annals of Statistics DOI pages` | 2026-12-24 | Resolved Kiefer (1974) |
| arXiv / PMLR / Project Euclid via `search_web` | `"Bayesian Experimental Design: A Review" Chaloner Verdinelli 1995 Statistical Science DOI pages` | 2026-12-24 | Resolved Chaloner & Verdinelli (1995) |
| arXiv / PMLR via `search_web` | `"Understanding Black-box Predictions via Influence Functions" "1703.04730" PMLR 70 pages` | 2026-12-24 | Resolved Koh & Liang (2017) |
| arXiv / PMLR via `search_web` | `"Coresets for Data-efficient Training of Machine Learning Models" "PMLR 119" pages 6950` | 2026-12-24 | Resolved Mirzasoleiman et al. (2020) |
| arXiv / NeurIPS via `search_web` | `"Coresets via Bilevel Optimization for Continual Learning and Streaming" Borsos 2020 NeurIPS arXiv` | 2026-12-24 | Resolved Borsos, Mutný & Krause (2020) |
| arXiv / AAAI via `search_web` | `"GLISTER: Generalization based Data Subset Selection" Killamsetty 2021 AAAI arXiv` | 2026-12-24 | Resolved Killamsetty et al. (2021, AAAI) |
| arXiv / PMLR via `search_web` | `"GRAD-MATCH" "Killamsetty" PMLR 139 pages 5464` | 2026-12-24 | Resolved Killamsetty et al. (2021, ICML) |
| arXiv / NeurIPS via `search_web` | `"Gone Fishing: Neural Active Learning with Fisher Embeddings" Ash 2021 NeurIPS arXiv` | 2026-12-24 | Resolved Ash et al. (2021, BAIT) |
| arXiv / ICML via `search_web` | `"LESS: Selecting Influential Data for Targeted Instruction Tuning" Xia 2024 ICML arXiv` | 2026-12-24 | Resolved Xia et al. (2024, LESS) |
| Crossref API / Google Scholar | `https://api.crossref.org/works/<doi>` | 2026-12-24 | Crossref API and `doi.org` redirects queried directly for both monograph DOIs (resolved above); Google Scholar not directly accessible |
| zbMATH / MathSciNet | — | 2026-12-24 | Inaccessible from this environment (no direct API or credentials) |

*Note:* All 12 entries in `references.bib` were verified via publisher/DOI metadata (SIAM, OUP via Crossref API and `doi.org` 302 redirects), PMLR, Project Euclid, or arXiv pages; Google Scholar and zbMATH/MathSciNet were inaccessible from this environment.

## 2. Closest Prior Works (12 verified)

1. **Kiefer & Wolfowitz (1960)** — *The Equivalence of Two Extremum Problems*, Canadian J. Math. 12, 363–366, DOI `10.4153/CJM-1960-030-4`.
   - *Contribution:* Proves the equivalence between D-optimality (maximizing determinant of the information matrix) and G-optimality (minimizing maximum prediction variance) for approximate designs.
   - *Assumptions:* Linear regression, compact design space, continuous design measures.
   - *Relation:* Foundational optimality certificate for **H2**; applies to parameter-level D/G criteria rather than large-scale discrete task-aware V-/I-optimal selection.

2. **Kiefer (1974)** — *General Equivalence Theory for Optimum Designs (Approximate Theory)*, Ann. Statist. 2(5), 849–879, DOI `10.1214/aos/1176342810`.
   - *Contribution:* Extends the equivalence theorem to general convex/concave design optimality functionals (including linear/A-/I-/V- and c-optimal criteria) via directional derivatives.
   - *Assumptions:* Approximate (continuous) designs on a compact set, convex optimality criterion.
   - *Relation:* Directly underpins **H2**'s directional-derivative gap certificate for V-/I-optimal selection; does not address scalable GPU/CPU stopping certificates on `m = 10^5–10^6` discrete candidate pools.

3. **Pukelsheim (2006 [1993])** — *Optimal Design of Experiments*, SIAM Classics in Applied Mathematics 50, DOI `10.1137/1.9780898719109`.
   - *Contribution:* Unified convex-analytic theory of information functions, Kiefer–Wolfowitz equivalence, and L-/A-/I-/c-optimality for linear parameter subsystems.
   - *Assumptions:* Linear models, positive semidefinite information matrices, continuous approximate designs.
   - *Relation:* Standard reference for **H1** (prediction-targeted linear criteria) and **H2** (duality/efficiency bounds); does not study frozen-embedding classification or discrete subset selection benchmarks.

4. **Atkinson, Donev & Tobias (2007)** — *Optimum Experimental Designs, with SAS*, Oxford University Press, DOI `10.1093/oso/9780199296590.001.0001`.
   - *Contribution:* Comprehensive monograph covering D-, A-, V-/I- (integrated prediction variance), and c-optimal designs alongside exchange algorithms.
   - *Assumptions:* Parametric statistical models (linear and generalized linear) with specified design spaces.
   - *Relation:* Establishes classical V-/I-optimal prediction criteria behind **H1**; predates modern neural embedding probes and bilevel/gradient-matching data selection.

5. **Chaloner & Verdinelli (1995)** — *Bayesian Experimental Design: A Review*, Statistical Science 10(3), 273–304, DOI `10.1214/ss/1177009939`.
   - *Contribution:* Reviews utility-based Bayesian experimental design, including posterior prediction and task-specific loss criteria beyond parameter variance.
   - *Assumptions:* Parametric prior and likelihood; utility expectation over posterior predictive distributions.
   - *Relation:* Conceptual bridge from parameter design to task-aware objectives in **H1**; differs from frequentist Fisher/`v_opt` selection on frozen embeddings.

6. **Koh & Liang (2017)** — *Understanding Black-box Predictions via Influence Functions*, ICML 2017, PMLR 70:1885–1894, `arXiv:1703.04730`.
   - *Contribution:* Adapts robust-statistics influence functions using Hessian-vector products to approximate the effect of upweighting a training point on a specific test prediction without retraining.
   - *Assumptions:* Smooth, twice-differentiable loss; invertible Hessian (approximated stochastically via LiSSA in deep models).
   - *Relation:* Canonical task-aware attribution method for **H1**; unlike feature-only `v_opt`, influence functions use both labels and a specific target test loss.

7. **Mirzasoleiman, Bilmes & Leskovec (2020)** — *Coresets for Data-efficient Training of Machine Learning Models* (CRAIG), ICML 2020, PMLR 119:6950–6960, `arXiv:1906.01827`.
   - *Contribution:* Selects weighted subsets maximizing a submodular facility-location bound so the subset gradient closely approximates the full training gradient, with convergence guarantees for incremental gradient methods.
   - *Assumptions:* Bounded gradient norms / Lipschitz smoothness; training-time access to per-example gradients (labels required).
   - *Relation:* Contrasts with **H1**: CRAIG matches full-dataset training gradients (label-dependent), whereas `v_opt` targets prediction variance purely from feature geometry without labels.

8. **Borsos, Mutný & Krause (2020)** — *Coresets via Bilevel Optimization for Continual Learning and Streaming*, NeurIPS 2020, `arXiv:2006.03875`.
   - *Contribution:* Formulates coreset selection as cardinality-constrained bilevel optimization (outer subset minimizes generalization/full-data loss, inner solves model parameters) solved via matching pursuit with NTK/proxy models.
   - *Assumptions:* Kernel/proxy linearization approximates deep network training dynamics.
   - *Relation:* Direct optimization-based precursor to task-aware selection (**H1**); TorchOED has not yet benchmarked `v_opt` against bilevel coresets.

9. **Killamsetty, Sivasubramanian, Ramakrishnan & Iyer (2021)** — *GLISTER: Generalization based Data Subset Selection for Efficient and Robust Learning*, AAAI 2021, `arXiv:2012.10630`.
   - *Contribution:* Frames data subset selection as mixed discrete-continuous bilevel optimization maximizing log-likelihood on a clean held-out validation set (with weakly submodular greedy selection).
   - *Assumptions:* Access to a clean labeled validation set representing the downstream task.
   - *Relation:* Direct task-targeted alternative to **H1**; unlike `v_opt`, GLISTER uses labeled validation targets directly rather than unlabeled covariate matrix `B`.

10. **Killamsetty, Sivasubramanian, Ramakrishnan, De & Iyer (2021)** — *GRAD-MATCH: Gradient Matching based Data Subset Selection for Efficient Deep Model Training*, ICML 2021, PMLR 139:5464–5474, `arXiv:2103.00123`.
    - *Contribution:* Selects weighted data subsets via orthogonal matching pursuit so subset gradients match the full training or validation gradient, with convergence guarantees.
    - *Assumptions:* Access to per-example gradients of training/validation losses; iterative re-selection during training.
    - *Relation:* Key modern task-aware baseline missing from TorchOED's **H1** experiments (listed as M4 need).

11. **Ash, Goel, Krishnamurthy & Kakade (2021)** — *Gone Fishing: Neural Active Learning with Fisher Embeddings* (BAIT), NeurIPS 2021, `arXiv:2106.09675`.
    - *Contribution:* Optimizes a tractable upper bound on MLE error via the trace of the inverse Fisher information matrix using Fisher embeddings, extending A-/V-optimal criteria to batch neural active learning.
    - *Assumptions:* Well-specified MLE asymptotics on neural penultimate representations (also cited in `papers/L14/AUDIT.md` as failure-regime context).
    - *Relation:* Closest Fisher-based active-learning counterpart to `v_opt` in **H1**; differs because L15 focuses on cold-start frozen-embedding `v_opt` with explicit dual lower-bound gaps (**H2**).

12. **Xia, Malladi, Gururangan, Arora & Chen (2024)** — *LESS: Selecting Influential Data for Targeted Instruction Tuning*, ICML 2024, `arXiv:2402.04333`.
    - *Contribution:* Introduces low-rank gradient similarity search adapted to Adam and variable-length sequences to select training subsets aligned with few-shot target task examples.
    - *Assumptions:* Pre-computed/projected gradients from warmup training and labeled target validation examples.
    - *Relation:* Demonstrates strong modern demand for task-aware selection (**H1**); operates with labeled gradients on LLM instruction tuning rather than unlabeled Fisher V-optimality.

*Cross-reference:* Failure-regime and leverage-sampling works (Box & Draper 1959; Wiens 1992; Ma, Mahoney & Yu 2015; Wang et al. 2017/2018/2019; Ai et al. 2021; Sener & Savarese 2018; Ash et al. 2020 BADGE; Farquhar et al. 2021; Hacohen et al. 2022; Sloman et al. 2022) are audited in [`papers/L14/AUDIT.md`](../L14/AUDIT.md).

## 3. Claim-by-Claim Verdict Table

| Claim | Closest Prior Work | Precise Difference | Verdict |
|---|---|---|---|
| **H1:** Task-targeted information criterion (`v_opt` / I-optimal on probe features) reduces the L14 failure gap | Atkinson et al. (2007); Chaloner & Verdinelli (1995); Ash et al. (2021, BAIT); Koh & Liang (2017); Mirzasoleiman et al. (2020); Killamsetty et al. (2021a,b); Borsos et al. (2020); Xia et al. (2024) | Prediction-oriented optimality (`v_opt`/I-opt) is classical, and on BANKING77 (#1865, `31a6063`) `v_opt` improves over `logdet` (`0.2802` vs `0.1679` at `k=500`; `0.6036` vs `0.5240` at `k=2000`) while remaining well below `random` (`0.4985`, `0.7258`). TorchOED has **no** `v_opt` results on CLINC150, other backbones, or against gradient-matching/bilevel/influence baselines. | **PARTIAL** (criterion KNOWN; empirical gap reduction observed on one dataset only and still below `random`) |
| **H2:** Certified equivalence-theorem stopping rule carries over to task-aware criterion at scale | Kiefer & Wolfowitz (1960); Kiefer (1974); Pukelsheim (2006 [1993]) | Classical directional-derivative equivalence bounds for convex approximate designs are **known**; #1865 reports small `Φ_V` gaps (`2.3e-5` / `1e-6`) on BANKING77, but a certified large-scale stopping rule (`m = 10^5–10^6`) with floating-point error certification has **not** been implemented or verified yet. | **UNCLEAR** (theory KNOWN for approximate designs; certified large-scale implementation NOT_RUN) |

## 4. Gap Statement & Target Venue Type

Classical optimal design theory (Kiefer & Wolfowitz 1960; Kiefer 1974; Pukelsheim 2006; Atkinson et al. 2007) provides task-targeted prediction criteria (I-/V-/c-optimality) and duality-based efficiency bounds, while modern ML data-selection methods (CRAIG, GRAD-MATCH, GLISTER, bilevel coresets, LESS, BAIT) target downstream task loss via gradients, influence, or Fisher embeddings. In TorchOED, `v_opt` (#1865, BANKING77 only) partially closes the L14 `logdet` accuracy gap (+11.2 pp at `k=500`, +8.0 pp at `k=2000`) with tight `Φ_V` lower-bound gaps, yet still trails `random` substantially (−21.8 pp, −12.2 pp) and remains associated with high-norm selection (`2.31–2.97×`). Before L15 can claim a publishable contribution, M2–M4 need: (1) `v_opt` on CLINC150 and a second backbone/target matrix `B`, (2) head-to-head comparisons against gradient-matching/bilevel/influence baselines, and (3) a certified large-scale equivalence-theorem stopping rule.

**Candidate target venue type:** Companion empirical/methods paper or combined study with L14 once task-aware baselines and multi-dataset results exist (no venue decision made).
