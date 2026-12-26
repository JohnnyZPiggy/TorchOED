# L14 Literature and Novelty Audit

**Date:** 2026-12-23 (updated 2026-12-26 for M6 revision #2393)
**Scope:** Empirical failure of deterministic information-optimal subset selection (`logdet`, `diversity`, `v_opt`) vs. uniform random sampling on frozen text embeddings (linear-probe protocol v2), oracle class-quota and geometric controls, and pre-registered prospective D3/D4 diagnostic associations across two backbones.

## 1. Search Log

| Database / Tool | Query | Date | Notes |
|---|---|---|---|
| Web search (`search_web`) | `"Optimal Subsampling for Large Sample Logistic Regression" Wang Zhu Ma 2018 JASA DOI` | 2026-12-23 | Resolved Wang, Zhu & Ma (2018) |
| Web search (`search_web`) | `Wang Yu Singh 2017 "A Computationally Efficient Algorithm for Optimal Subsampling" OR "IBOSS" Wang Yang Stufken 2019 JASA DOI` | 2026-12-23 | Resolved Wang, Yang & Stufken (2019) |
| Web search (`search_web`) | `"Optimal Subsampling for Generalized Linear Models" Ai Yu Zhang Wang 2021 OR Yu Wang Ai Zhang 2022 JASA DOI` | 2026-12-23 | Resolved Ai, Yu, Zhang & Wang (2021) |
| Web search (`search_web`) | `Ma Mahoney Yu 2015 "A Statistical Perspective on Algorithmic Leveraging" JMLR arXiv` | 2026-12-23 | Resolved Ma, Mahoney & Yu (2015) |
| Web search (`search_web`) | `"Gone Fishing: Neural Active Learning with Fisher Embeddings" Ash Goel Krishnamurthy Kakade 2021 BAIT arXiv` | 2026-12-23 | Resolved Ash et al. (2021) |
| Web search (`search_web`) | `"Deep Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds" Ash 2020 BADGE arXiv` | 2026-12-23 | Resolved Ash et al. (2020) |
| Web search (`search_web`) | `Sener Savarese 2018 "Active Learning for Convolutional Neural Networks: A Core-Set Approach" arXiv` | 2026-12-23 | Resolved Sener & Savarese (2018) |
| Web search (`search_web`) | `"A Basis for the Selection of a Response Surface Design" Box Draper 1959 JASA DOI` | 2026-12-23 | Resolved Box & Draper (1959) |
| Web search (`search_web`) | `"A Review of Robust Design" OR "Minimax designs for approximately linear regression" Wiens 1992 DOI` | 2026-12-23 | Resolved Wiens (1992) |
| Web search (`search_web`) | `"On Statistical Bias in Active Learning" Farquhar Gal Rainforth 2021 arXiv` | 2026-12-23 | Resolved Farquhar, Gal & Rainforth (2021) |
| Web search (`search_web`) | `"Active Learning on a Budget: Opposite Strategies Suit High and Low Budgets" Hacohen Dekel Weinshall 2022 arXiv` | 2026-12-23 | Resolved Hacohen, Dekel & Weinshall (2022) |
| Web search (`search_web`) | `"When Does Active Learning Work" OR "Cold-Start" active learning "Typicality" OR "D-optimal" "prediction" "misspecification" DOI arXiv` | 2026-12-23 | Resolved Sloman et al. (2022) |

*Note:* zbMATH and MathSciNet were not accessible from this environment. Crossref API returned HTTP 429 rate-limit earlier in the session; all bibliographic entries in `references.bib` were verified via publisher/repository search pages or arXiv.

## 2. Closest Prior Works (13 verified)

1. **Box & Draper (1959)** — *A Basis for the Selection of a Response Surface Design*, JASA 54(287), 622–654, DOI `10.1080/01621459.1959.10501525`.
   - *Contribution:* Classic proof that variance-minimizing optimal designs can be severely suboptimal for integrated prediction MSE when the fitted model is misspecified and bias dominates.
   - *Assumptions:* Low-dimensional polynomial response surfaces, continuous design regions, squared-bias vs variance decomposition.
   - *Relation:* Foundational ancestor of **H1** (parameter precision vs prediction loss under misspecification); does not study discrete `logdet` embedding selection, label-shift diagnostics, or quota repairs (**H2**).

2. **Wiens (1992)** — *Minimax designs for approximately linear regression*, J. Statist. Plann. Inference 31(3), 353–371, DOI `10.1016/0378-3758(92)90142-F`.
   - *Contribution:* Shows classical D/A designs concentrate at boundary points and incur high minimax MSE under approximate model misspecification, motivating spread-out robust designs.
   - *Assumptions:* Approximately linear regression with bounded $L_2$ discrepancy over a compact domain.
   - *Relation:* Direct theoretical precursor to outlier/boundary amplification in **H1**; does not evaluate frozen LLM embedding classification or exact class-quota repairs (**H2**).

3. **Ma, Mahoney & Yu (2015)** — *A Statistical Perspective on Algorithmic Leveraging*, JMLR 16, 861–911, `arXiv:1306.5362`.
   - *Contribution:* Proves neither leverage-score sampling nor uniform sampling uniformly dominates the other in statistical bias and variance for linear regression, motivating shrunk-leverage (SLEV) and unweighted variants.
   - *Assumptions:* Linear regression with full-rank design matrix; randomized importance-weighted subsampling.
   - *Relation:* Closely matches **H1**'s D4 leverage-ratio diagnostic mechanism; differs in focusing on unweighted deterministic `logdet`/`v_opt` subset selection for multiclass classification and testing quota repairs (**H2**).

4. **Wang, Yu & Singh (2017)** — *On Computationally Tractable Selection of Experiments in Measurement-Constrained Regression Models*, JMLR 18(143), 1–41, `arXiv:1601.02068`.
   - *Contribution:* Introduces continuous relaxations with sampling or greedy post-processing to select small informative subsets from large candidate pools under measurement constraints, with theoretical approximation guarantees for linear regression and GLM extensions.
   - *Assumptions:* Well-specified regression/GLM models; variance/information optimality implies low downstream prediction error.
   - *Relation:* Direct methodological precursor to **H1**: exemplifies tractable Fisher/information-based subset selection whose assumptions break down on frozen-embedding multiclass linear probes where high-norm/leverage selection is associated with severe accuracy loss.

5. **Wang, Zhu & Ma (2018)** — *Optimal Subsampling for Large Sample Logistic Regression*, JASA 113(522), 829–844, DOI `10.1080/01621459.2017.1292914`.
   - *Contribution:* Derives A-optimal (minimum MSE / L-optimal) randomized subsampling probabilities (OSMAC) with inverse-probability weighting for large-sample logistic regression.
   - *Assumptions:* Well-specified binary logistic regression, asymptotically large subsample, inverse-probability weighting corrects selection bias.
   - *Relation:* Contrasts with **H1**: L14 studies *unweighted* deterministic `logdet`/`v_opt` selection in multiclass embedding probes without IPW correction, where selection strongly hurts accuracy.

6. **Wang, Yang & Stufken (2019)** — *Information-Based Optimal Subdata Selection for Big Data Linear Regression*, JASA 114(525), 393–405, DOI `10.1080/01621459.2017.1408468`.
   - *Contribution:* Introduces IBOSS, a deterministic D-optimal-inspired subdata selection rule choosing extreme covariate values to minimize parameter variance.
   - *Assumptions:* Well-specified linear regression; extreme points are maximally informative rather than noisy/mislabeled or off-manifold.
   - *Relation:* Direct methodological target of **H1**: IBOSS-style extreme/high-norm selection is associated with the `logdet`-only D3 (`1.29–1.90×`) and D4 (`1.78–4.42×`) ratios (`diversity` reaches D3 `1.19×` and D4 `4.74×`) in L14.

7. **Ai, Yu, Zhang & Wang (2021)** — *Optimal Subsampling Algorithms for Big Data Regressions*, Statistica Sinica 31(2), 749–772, DOI `10.5705/ss.202018.0439`.
   - *Contribution:* Generalizes A-optimal subsampling with IPW correction to generalized linear models (Poisson, logistic, etc.).
   - *Assumptions:* Correctly specified GLMs, asymptotic normality, importance weighting.
   - *Relation:* Context for **H1**: shows why unweighted deterministic design criteria differ from IPW-corrected optimal subsampling.

8. **Sener & Savarese (2018)** — *Active Learning for Convolutional Neural Networks: A Core-Set Approach*, ICLR 2018, `arXiv:1708.00489`.
   - *Contribution:* Formulates batch active learning as $k$-center geometric covering in learned representation space, noting uncertainty heuristics fail under batch correlation.
   - *Assumptions:* Geometric covering radius controls generalization error via Lipschitz continuity.
   - *Relation:* Direct baseline for `diversity` in **H1** (which also trails `random` on BANKING77 and CLINC150 at $k \in \{500, 2000\}$ with D3/D4 amplification).

9. **Ash, Zhang, Krishnamurthy, Langford & Agarwal (2020)** — *Deep Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds*, ICLR 2020, `arXiv:1906.03671`.
   - *Contribution:* Introduces BADGE, combining gradient-norm uncertainty with $k$-means++ diversity in gradient embedding space.
   - *Assumptions:* Iterative labeled pool updates; gradient embeddings capture both uncertainty and diversity.
   - *Relation:* Contrasts with **H1**: BADGE mixes uncertainty and diversity, whereas L14 isolates pure feature-based information optimality (`logdet`, `v_opt`, `diversity`) in cold-start selection.

10. **Ash, Goel, Krishnamurthy & Kakade (2021)** — *Gone Fishing: Neural Active Learning with Fisher Embeddings*, NeurIPS 2021, `arXiv:2106.09675`.
    - *Contribution:* Introduces BAIT, selecting batches to minimize the trace of the inverse Fisher information matrix (A/V-optimal style criterion) for neural active learning.
    - *Assumptions:* Well-specified MLE asymptotics on neural penultimate representations.
    - *Relation:* Closest modern neural-AL counterpart to `v_opt` in **H1**; L14 highlights failure modes of Fisher/information selection in cold-start high-class-count probes.

11. **Farquhar, Gal & Rainforth (2021)** — *On Statistical Bias in Active Learning: How and When to Fix It*, ICLR 2021, `arXiv:2101.11665`.
    - *Contribution:* Formalizes active-learning sampling bias and introduces unbiased risk estimators (LURE), showing bias hurts underparameterized models (such as linear probes) while sometimes regularizing overparameterized networks.
    - *Assumptions:* Known acquisition probabilities (randomized active learning).
    - *Relation:* Strongly supports **H1**'s mechanism for linear probes; does not study deterministic `logdet` or prove why class quotas fail (**H2**).

12. **Hacohen, Dekel & Weinshall (2022)** — *Active Learning on a Budget: Opposite Strategies Suit High and Low Budgets*, ICML 2022, PMLR 162:8175–8195 (`https://proceedings.mlr.press/v162/hacohen22a.html`, verified 2026-12-26; `arXiv:2202.02794`).
    - *Contribution:* Shows a budget phase transition: low budgets require typical (dense) examples (TypiClust), whereas high budgets benefit from atypical/boundary examples.
    - *Assumptions:* Deep image classification benchmarks with unsupervised cluster density as typicality.
    - *Relation:* Aligns with **H1** (why atypical/boundary-seeking selection loses at low budgets); L14 evaluates frozen text embeddings, shows an oracle class-quota control (**H2**) and geometric caps fail to close the gap, and tests prospective D3/D4 associations across two backbones (**H3**).

13. **Sloman, Oppenheimer, Broomell & Shalizi (2022)** — *Characterizing the robustness of Bayesian adaptive experimental designs to active learning bias*, `arXiv:2205.13698`.
    - *Contribution:* Analyzes how active learning bias worsens under model misspecification in Bayesian adaptive experimental design.
    - *Assumptions:* Low-dimensional scientific models with adaptive sequential design.
    - *Relation:* Complementary misspecification theory for **H1**; L14 supplies real-text multiclass embedding evidence and negative quota-repair results (**H2**).

## 3. Claim-by-Claim Verdict Table

| Claim | Closest Prior Work | Precise Difference | Verdict |
|---|---|---|---|
| **H1:** Failure regime where `logdet`/`diversity`/`v_opt` lose to `random` (associated with outlier amplification & label shift) | Box & Draper (1959); Wiens (1992); Ma, Mahoney & Yu (2015); Wang, Yu & Singh (2017); Hacohen et al. (2022); Farquhar et al. (2021) | Classical statistics (misspecification bias, leverage variance) and low-budget active-learning failure are **known**. Quantifying per-selector gaps on frozen LLM embedding linear probes — `logdet` −33.2/−20.0 pp (BANKING77) and −13.5/−15.7 pp (CLINC150), `v_opt` −21.8/−12.2 pp (BANKING77 only, #1865), `diversity` −40.8/−12.9/−14.2/−6.1 pp — alongside exact `logdet`/`v_opt` objectives and D1–D4 ratios is an empirical characterization, not a new theoretical failure principle. | **PARTIAL** (mechanism KNOWN; LLM-probe `logdet`/`v_opt` empirical regime PLAUSIBLY NEW) |
| **H2:** Oracle class-quota control (§287) and cluster-quota / geometric interventions do not close the gap (negative) | Hacohen, Dekel & Weinshall (2022); Ma, Mahoney & Yu (2015) | Showing that an **oracle ground-truth proportional class-quota control** (`logdet_prop`, D2 TV = 0.005–0.067; not a deployable unlabeled fix) still trails `strat_random` by **11.5–28.6 pp** ($-33.72$ to $-49.95$ in units of seed SE, fixed test split) supports only that class proportions alone do not explain the failure; unit-norm (`s-rq1-normalized`, P1 1/6 MISS) and top-10% leverage cap (`s-rq1-leverage-cap`, trails `random` 8/8) also leave gaps. | **PLAUSIBLY NEW** (negative controlled ablations) |
| **H3:** Pre-registered prospective D3/D4 diagnostic associations before probe training | Ma, Mahoney & Yu (2015) (leverage); Hacohen et al. (2022) (typicality) | Prospective tests **RAN** and merged: on `SmolLM2-135M`, D3/D4 flagged failures on DBpedia-14 (`reports/s-rq1-prospective/summary.md`, #2273: P1/P2 HIT, P3 4/4 HIT) and LEDGAR (`reports/s-rq1-prospective-3/summary.md`, #2294: P1/P2 HIT, P3 4/4 HIT), but missed on a second backbone `all-MiniLM-L6-v2` (`reports/s-rq1-backbone2/summary.md`, #2313: P1 2/4 MISS, P2 0/4 MISS, P3 5/8). Observational associations only. | **PARTIAL / BACKBONE-DEPENDENT** (prospective tests completed; does not transfer across backbones) |

## 4. Gap Statement & Target Venue Type

The classical design literature (Box & Draper 1959; Wiens 1992) and algorithmic leveraging theory (Ma, Mahoney & Yu 2015) establish that variance/leverage-optimal selection can hurt prediction under misspecification, while recent active-learning work (Farquhar et al. 2021; Hacohen et al. 2022) documents sampling bias and low-budget failure. However, deterministic Fisher/`logdet`/`v_opt` subset selection remains widely promoted (e.g., IBOSS, BAIT-style objectives). L14 contributes a tightly controlled empirical falsification on two frozen-embedding multiclass benchmarks (BANKING77, CLINC150) paired with the §287 coverage-limit theorem and a decisive negative ablation: **exact proportional class quotas remove label shift yet still leave `logdet_prop` 11.5–28.6 pp below stratified random**, pinpointing within-class outlier amplification (D3/D4).

**Candidate target venue type:** Short ML/statistics empirical or negative-results letter (no-mandatory-fee preference; consider checking overlap with L15 before drafting; no venue decision made).
