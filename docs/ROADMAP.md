# TorchOED roadmap (detailed plan, Scientist decision 2026-11-28)

This file details the phases in [`VISION.md`](VISION.md). If the two ever disagree, `VISION.md` wins. The Architect drafts each `docs/WEEK_GOAL.md` from the current phase section below. At the start of each phase it adds that phase's capability rows to [`CAPABILITY_MATRIX.md`](CAPABILITY_MATRIX.md). Like `VISION.md`, this file changes only by committing a Scientist decision.

Decision of 2026-11-28 (in chat with the Architect: "全加，P9 提前，同时把新的整体研发计划全面细化下"): add P7–P10 and the infrastructure block I. Order after 1.0: **P5 → I → P9 → P7 → P6 → P8 → P10**.

Decision of 2026-12-09 (Scientist): adopt Differentiable OED, Decision-Focused OED, GPU information optimization primitives, foundation-model data selection, Multi-Objective OED, Causal OED and Quantum OED. Defer distributed OED, cross-hardware development and TorchLab. The updated order is **P5 → I → P9 → P7 → P6 → P8 → P10 → P11 → P12 → P13 → P14 → P15 → P16 → P17 → S**. The Architect may refine the proposed phase sizing, capabilities, literature/reuse assessments, benchmarks and gates within this approved scope.

## 1. Order and week blocks

Weeks are goal weeks; they advance when their goals are met (VISION.md, weekly cadence). Every 4th week is a consolidation week (C).

| Weeks | Block | Theme |
|---|---|---|
| 19 | P2.5 (end) | Studio analysis, REML prediction, held-out H52–H54 |
| 20 | C | release 0.x; JOSS wording → technical report in README/website |
| 21–23, 24 C | **P3** | torch-native frontier (approximate, nonlinear, Bayesian, minimax, 10⁶ scale) |
| 25–27, 28 C | **P4** | ecosystem and **1.0**; technical report v1 (arXiv); hosted Studio |
| 29–31, 32 C | **P5** | cuOED GPU backend |
| 33–35, 36 C | **I** | OEDBench + certified design catalogue, MCP server, R bridge |
| 37–39, 40 C, 41–43, 44 C | **P9** | robust and game-theoretic design |
| 45–47, 48 C, 49–51, 52 C | **P7** | Bayesian and adaptive design with neural estimators |
| 53–55, 56 C | **P6** | TorchOED Mobile |
| 57–59, 60 C, 61–63, 64 C | **P8** | inverse problems and dynamical systems |
| 65–67, 68 C, 69–71, 72 C | **P10** | experimentation platform and ML data selection |
| 73–75, 76 C | **P11** | GPU information optimization primitives (priority S) |
| 77–79, 80 C | **P12** | Differentiable OED (priority S) |
| 81–83, 84 C | **P13** | Decision-focused OED (priority S) |
| 85–87, 88 C | **P14** | Foundation-model training data selection (priority S) |
| 89–91, 92 C | **P15** | Multi-objective OED (priority A) |
| 93–95, 96 C | **P16** | Causal OED (priority B) |
| 97–99, 100 C | **P17** | Quantum OED (priority B) |
| after P17, then ongoing | **S** | state-of-the-art integration and long-term upkeep |

## 2. Rules for every post-P2.5 phase

1. **Phase entry.** The Architect makes the landscape/reuse decision: what exists, what is validated against what, and which reference implementations can serve as oracles. The Scientific Mentor helps solve mathematical/scientific problems and does not review,approve or gate development (Scientist decision2026-12-03,Issue#548). A gate document still goes through independent mathematical verification. Then matrix rows are added. No feature code starts before its gate; a pending Mentor answer is not an approval prerequisite.
2. **Packaging.** Each new direction lives behind an optional extra (`torchoed[cuda]`, `torchoed[bayes]`, `torchoed[inverse]`, `torchoed[platform]`) or a separate package (`torchoed-studio`, `torchoed-mcp`, the R package). The core library's runtime dependency stays torch only.
3. **Evidence.** Every numerical claim needs an exact small oracle (closed form, Fraction or enumeration). Every capability needs an external published reference where one exists (R via `r-oracle.yml`; otherwise NOT_RUN, recorded). Each week adds 2–4 frozen held-out cases. GPU numbers are same-host only.
4. **Signature.** Each phase exit shows at least one of the four signatures on a published example: certificate, measured GPU speed-up at equal quality, autograd/neural model, or grid-free differentiable design.
5. **Size.** Weeks are sized for 2 Engineer tasks in flight plus the GPU track (Scientist decision 2026-11-26). Each week has at most 3 goals.
6. **Technical report.** Every minor release updates `docs/TECH_REPORT.md`, the arXiv source from P4 on: methods, certificates, oracle evidence, the held-out record and GPU curves. There is no journal or conference submission until the Scientist calls the project complete, and then only to a venue with no publication fee (VISION.md, Publication).

## 3. Phase details

### P3: torch-native frontier (weeks 21–23)
- **W21 approximate designs.** Continuous-weight designs on a candidate set via multiplicative, vertex-exchange and REX-type algorithms, batched on GPU. Certificates come from the equivalence theorem: D needs max sensitivity ≤ p; A and I use the analogous bounds. Efficient rounding to n runs (Pukelsheim–Rieder) with the rounding loss reported. One internal backend interface routes search-heavy kernels (groundwork for P5). Oracle: R `OptimalDesign` (REX) on published examples.
- **W22 nonlinear and Bayesian.** Local designs for user `f(x, θ)` via autograd Jacobians: Michaelis–Menten, Emax, exponential decay, logistic. Pseudo-Bayesian D/A/I by batched prior Monte Carlo, with MC standard errors. Oracles: closed-form local designs from the literature, plus `ICAOD` and `acebayes` published examples.
- **W23 minimax and scale.** Standardized maximin-efficiency designs over parameter sets, solved as approximate designs with a duality-gap certificate. GPU exchange to 10⁶ candidates using the Mentor #125 pair-screening bound. Same-host CPU vs GPU curves on every GPU type obtained.
- **Exit.** The published nonlinear, Bayesian and minimax designs are reproduced. Same-host curves are recorded.

### P4: ecosystem and 1.0 (weeks 25–27; release in week 28)
- BoTorch/Ax adapters for sequential batches (`next_batch` ↔ Ax trials), grid-free gradient-based continuous design, discrete choice designs (`idefix` oracle), incomplete block and crossover designs (`agricolae` / `crossdes` oracles).
- API freeze, semver and deprecation policy, migration notes.
- Week 28: **1.0** on PyPI (needs the Scientist's token). Technical report v1 goes to arXiv. Studio is hosted on Hugging Face Spaces (free tier; Scientist decision 2026-11-28, 2A).
- **Exit.** Every P4 row is complete. 1.0 is released. Report v1 is public.

### P5: cuOED (weeks 29–31)
- **Entry (Scientist decision 2026-12-01: "不完全自研，就是跟踪检索当前所有开源的cuda算子或者triton算子等算法库，能直接调用就调用，不要重复造轮子").** An Architect landscape/reuse survey comes first: maintained open-source CUDA and Triton kernels, batched dense linear algebra, reductions and top-k primitives, GPU LP/conic solvers, and what `torch.compile` already generates. For each need (batched exchange scoring, low-rank updates, certificate evaluation, first-order solvers) the survey records candidate libraries with licence, maintenance status, install burden and a measured same-host trial. Survey entries are claims to verify, not facts.
- **Decision rule per need:** call an existing library through a thin optional adapter when it meets the exit tolerances; write an own Triton kernel only for a gap the survey and a profile both show; write raw CUDA only where Triton is measured to be the limit. Every adapter and kernel records the library name and exact version, and the report states which parts are reused and which are new.
- GPU first-order solvers for approximate designs: Frank–Wolfe with away steps, and mirror descent on the simplex. Where the problem is an LP or conic program (e.g. discretized minimax, E-optimality), use PDHG-type solvers in the style of cuPDLP / CuClarabel, through thin optional adapters if a maintained package exists (Reuse before build).
- FP32/TF32 search; every reported certificate re-verified in float64.
- **Exit.** Same-host CPU vs PyTorch-GPU vs cuOED curves up to 10⁶ (10⁷ if memory allows). Designs and certificates equal to the float64 CPU path within stated tolerances. The report lists reused versus new components.

### I: infrastructure (weeks 33–35)
- **I1 OEDBench and certified design catalogue.** A frozen problem suite with a JSON problem schema (model, region, constraints, n, criterion). Runners for TorchOED and for the R packages via `r-oracle.yml`. A results page. The catalogue holds the best known design for standard problems (factorial and response-surface models for k ≤ 8 on cube, sphere and simplex regions; D, A and I), each with its certified efficiency lower bound. Released with a Zenodo DOI (free).
- **I2 MCP server.** A separate package, `torchoed-mcp`: tools for generate, evaluate, compare, fit and profile. Stateless, calling public API only, tested against direct library calls.
- **I3 R bridge.** An R package `torchoed` via `reticulate`: thin wrappers returning data frames, tested on `r-oracle.yml`. Distributed through GitHub/r-universe (free); a CRAN submission needs a Scientist decision.
- **Exit.** The catalogue covers ≥ 100 problems with certificates. MCP and R bridge run the published Studio examples end to end.

### P9: robust and game-theoretic design (weeks 37–39 and 41–43)
- **Entry.** An Architect landscape/reuse assessment covering minimax and maximin-efficiency OED, model-robust designs, distributionally robust OED, and minimax-regret designs, with a novelty check for each item below.
- **Capabilities.**
  - Maximin efficiency over parameter boxes and finite model sets, with general-equivalence-theorem certificates for minimax criteria (statement fixed in the gate).
  - Model-robust compound and maximin designs across candidate models.
  - **Relative (minimax-regret) robust designs**: maximize the worst-case ratio to the per-scenario optimum, the design analogue of relatively robust decisions.
  - Distributionally robust Bayesian designs: worst-case expected efficiency or EIG over prior ambiguity sets (moment, φ-divergence, Wasserstein).
  - **Game view**: design vs nature as a zero-sum game. Nature's mixed strategy is the least favourable prior. Saddle points are computed by GPU first-order methods (extragradient / PDHG), with duality-gap certificates.
- **Oracles.** Closed-form minimax designs from the literature, `ICAOD` minimax examples, and exact small cases by LP or enumeration.
- **Exit.** Published minimax designs reproduced, with certificates. If the Architect's evidence-based assessment supports novelty, a methods-paper draft goes to the Scientist, who decides whether to write it.

### P7: Bayesian and adaptive design with neural estimators (weeks 45–47 and 49–51)
- **Entry.** Reuse check of Pyro's `contrib.oed` and other maintained EIG libraries (adapter vs build).
- **Capabilities.**
  - EIG estimators: nested Monte Carlo, prior contrastive estimation, and variational posterior/marginal bounds. Each reports its bias direction and MC standard error.
  - Gradient-based static Bayesian designs via reparameterization; implicit (likelihood-free) models.
  - Amortized sequential design: policy networks in the Deep Adaptive Design family, trained on GPU, deployed through `next_batch`.
- **Oracles.** Linear-Gaussian EIG in closed form, ½·log det(I + σ⁻² Σ_θ^{1/2} XᵀX Σ_θ^{1/2}). Published DAD benchmarks (e.g. location finding) reproduced within the reported spread. `acebayes` examples.
- **Exit.** Closed-form EIG matched within stated MC error. One published adaptive benchmark reproduced. Package `torchoed[bayes]`.

### P6: TorchOED Mobile (weeks 53–55)
- Android and iOS apps from Studio, as one codebase (e.g. Capacitor). Features: offline replay, connecting to a Studio server or the user's machine, viewing and running a design, entering responses, fit and profiler.
- Automated workflow tests in mobile emulation.
- App-store accounts and fees: Scientist decision.
- **Exit.** The published Studio examples run end to end on both platforms.

### P8: inverse problems and dynamical systems (weeks 57–59 and 61–63)
- **Capabilities.**
  - **Sensor placement for linear Bayesian inverse problems**: A- and D-optimal designs with randomized trace and log-det estimators (Hutchinson, Lanczos) and adjoint gradients by autograd. Sparsity-relaxed weights, then rounding, with the rounding loss reported. Scales to 10⁶ parameters on GPU.
  - A pure-torch finite-difference Poisson / advection–diffusion example (no FEniCS dependency).
  - **Dynamical systems**: optimal sampling times for ODE models (`torchdiffeq` as an optional extra), and input design for linear state-space identification (frequency-domain Fisher information), including identification-for-control criteria.
  - Population PK/PD sampling designs.
- **Oracles.** Dense exact small inverse problems, and `PopED` published examples via `r-oracle.yml`.
- **Exit.** A PopED example matched. A 10⁶-parameter sensor placement with a certified bound checked against a dense small instance. Package `torchoed[inverse]`.

### P10: experimentation platform and ML data selection (weeks 65–67 and 69–71)
- **Online experiments.**
  - Power and sample size for means and proportions.
  - CUPED / regression adjustment.
  - Stratified and blocked randomization.
  - Group-sequential designs with alpha spending.
  - Always-valid sequential tests.
- **ML data selection.**
  - D/V-optimal subset selection on embeddings.
  - Determinant-based batch selection.
  - Evaluation-set selection that estimates a model's score from n items with a stated standard error.
- **Oracles.** R `pwr` and `gsDesign` examples; exact enumeration on small selection problems; honest baselines (random, k-center), measured only.
- **Exit.** The `pwr` and `gsDesign` examples are matched. A frozen data-selection benchmark is reported as-is. Package `torchoed[platform]`.

### Post-P10 research program (Scientist decision 2026-12-09)

**Scope and execution.** P11–P17 are approved research directions, with provisional three-goal-week blocks and a consolidation week each. The Architect reviews the plan against current theory, actual code and available resources, and expands it into concrete phased deliverables. Complete P10 before dispatching these new feature phases. Each phase entry records a literature/reuse assessment, independent mathematical gates, specific API contracts, bounded tasks and frozen evaluation cases. Existing phases, approved modularization and the ordinary SAE role boundaries continue. Use ordinary CPU and a single available GPU, open datasets, small open models and simulated experiments. Distributed/multi-GPU OED, cross-platform hardware development and autonomous laboratory integration (TorchLab) are deferred. No quantum hardware or physical laboratory is required. Follow the existing compute cap, licence checks, torch-only core, optional extras, held-out and publication policy. Each matrix row applies the completeness rule to its own mathematical domain; record reasoned N/A for genuinely inapplicable D/A/I, diagnostics or augmentation fields. Efficiency certificates, statistical uncertainty, gradient error and empirical downstream metrics have separate meanings.

### P11: GPU information optimization primitives (weeks 73–75, priority S; consolidation W76)

**Dependencies:** P5, the modular architecture and SAE reuse-first kernel workflow.

- W73 — Inventory shared operators: Fisher/Gram/Gauss–Newton assembly, rank-one and rank-k updates, logdet/trace-inverse/spectral estimates, simplex and spectraplex projections, KL/entropy updates, sensitivity reductions and exchange/top-k selection. Extract actual reusable implementations into their owning operators/criteria/certificates modules; preserve public APIs.
- W74 — Profile selected search-heavy paths. Compare torch-native execution and maintained optional accelerator implementations. Build a fused Triton kernel only when a measured gap justifies it; raw CUDA follows the existing P5 measured-limit policy. Support chunked single-device execution for memory-bounded problems.
- W75 — Benchmark operator accuracy, memory, kernel and end-to-end time separately; document input shapes, precision, device, synchronization and equal-quality conditions. Reuse the operators in at least two existing solver families where meaningful.
- **Oracles and exit:** dense float64 reference calculations, analytic low-rank cases and exact small selection oracles; same-host CPU/PyTorch CUDA/optional optimized path at matched accuracy. Publish at least one reproducible performance improvement or a documented reuse decision with measured results. Report peak memory and preserve final float64 certificate checks. No new compulsory numerical dependency.

### P12: Differentiable OED (weeks 77–79, priority S; consolidation W80)

**Dependencies:** P5, P7, P11.

- W77 — Specify differentiable continuous-weight design and the derivative of a regularized optimum, including uniqueness, active-set changes, singular matrices and non-differentiable regimes. Compare unrolled differentiation and implicit KKT/adjoint differentiation; inspect maintained differentiable optimization libraries before choosing a thin adapter or torch implementation.
- W78 — Implement a composable autograd design layer for selected verified D/A/I or regularized objectives. Reuse factorization, Hessian-vector and projection primitives; keep matrix-free adjoints where they reduce measured cost. Separate solve residual, gradient residual and objective certificate.
- W79 — Demonstrate end-to-end learning of features or model parameters through a design layer; evaluate a continuous relaxation for discrete selection, with rounding and its effect reported. Preserve the ordinary nondifferentiable solver API.
- **Oracles and exit:** analytic small derivatives, central finite differences away from active-set switches, torch gradcheck in float64 and a frozen small downstream-learning task. Compare gradient accuracy, runtime and memory for unrolled versus implicit methods. Define behavior at degenerate optima explicitly in the gate.

### P13: Decision-focused OED (weeks 81–83, priority S; consolidation W84)

**Dependencies:** P7, P9, P12.

- W81 — Formalize expected value of sample information (EVSI): E_y[max_a E[u(a,θ)|y,d]] - max_a E[u(a,θ)], including experiment cost and a consistent prior/likelihood model. Specify expected regret and robust decision-focused variants with their ambiguity sets. Review goal-oriented Bayesian design and decision-focused learning.
- W82 — Implement finite-state/action evaluation and sample-based or differentiable downstream decision layers. Use existing Bayesian estimators, robust optimization and differentiable solvers. State bias/uncertainty of nested estimates and any certified bounds under explicit assumptions.
- W83 — Reproducible small inventory, pricing or resource-allocation decision example using synthetic data; compare against random, conventional EIG and appropriate decision-aware published baselines at equal experimental budget. Extend to robust regret when a verified gate supports it.
- **Oracles and exit:** exact enumeration of prior, observations and actions; check nonnegative gross EVSI, feasibility and expected utility/regret against the independent oracle. Frozen downstream-utility benchmark with uncertainty, experiment cost and risk recorded separately. Demonstrate at least one verified decision-focused workflow.

### P14: Foundation-model training data selection (weeks 85–87, priority S; consolidation W88)

**Dependencies:** P10, P11; reuse P12 where suitable.

- W85 — Define D/V-optimal and regularized logdet subset criteria on embedding or gradient sketches, with sample costs and optional group coverage constraints. Study target-gradient similarity, influence approximations, diversity and established selection baselines; survey maintained implementations and open model/data licences.
- W86 — Implement scalable batched selection, low-rank gradient sketches and budgeted subset optimization using P10 selection and P11 primitives. Report sketch distortion, memory, objective gaps and rounding/submodular guarantees only under verified assumptions. Support small open language models and parameter-efficient fine-tuning via optional adapters.
- W87 — Freeze a resource-bounded instruction-tuning or classification task; compare random, embedding diversity, gradient similarity and information-based selection at matched subset size and training budget. Keep held-out evaluation data separate from selection/tuning; report downstream metrics across seeds, training time and memory. Include evaluation-set selection as a separate task if useful.
- **Oracles and exit:** exact enumeration on small candidate sets and dense sketch checks; one public, licensed, small-model end-to-end benchmark with fixed data split, model revision, optimizer budget and seed protocol. Selection objective guarantees and empirical generalization are evaluated separately. No large-scale model pretraining or paid compute requirement.

### P15: Multi-objective OED (weeks 89–91, priority A; consolidation W92)

**Dependencies:** P3, P9, P11.

- W89 — Define normalized D/A/I/E, prediction quality, experiment cost and robust-risk objectives. Reuse compound criteria; establish scalarization, epsilon-constraint and feasibility/duality results under explicit convexity assumptions. Characterize supported Pareto points and discrete/nonconvex limitations.
- W90 — Implement weighted and epsilon-constrained optimization for verified objective combinations; reuse batched tensor solvers for frontier construction. Preserve feasibility, expose objective vectors and report per-design certificates or LOCAL_ONLY status.
- W91 — Construct reproducible Pareto fronts on small industrial and robust-design examples; add an optional Studio visualization through public APIs during consolidation where appropriate.
- **Oracles and exit:** analytic tradeoff or exhaustive small integer-design enumeration; compare returned frontier against reference optimization and dominance checks within declared tolerances. Demonstrate feasible cost-information tradeoffs, with coverage limitations and objective normalization documented.

### P16: Causal OED (weeks 93–95, priority B; consolidation W96)

**Dependencies:** P7, P10, P13.

- W93 — Specify structural causal models, observational versus interventional likelihood, allowable interventions and identification assumptions (including graph uncertainty and hidden confounding where explicitly modeled). Review active causal discovery and optimal intervention design. Start with finite known model families and small synthetic structural equations.
- W94 — Implement Bayesian intervention selection for graph/parameter information gain and decision-relevant causal effects, using existing posterior and utility machinery. Evaluate uncertainty and cost under explicit intervention constraints.
- W95 — Freeze simulated linear/nonlinear causal benchmarks with known ground truth; compare observational, random intervention and suitable active-selection baselines at matched intervention budget. Separate graph recovery, effect estimation and utility metrics.
- **Oracles and exit:** exact small discrete causal model, analytic intervention effects and simulated ground truth; demonstrate one end-to-end intervention-selection workflow with explicit identifiability conditions and calibrated uncertainty where applicable. No physical interventions or human-subject experiments.

### P17: Quantum OED (weeks 97–99, priority B; consolidation W100)

**Dependencies:** P3, P7, P11.

- W97 — Define density matrices, positive-operator-valued measurements (POVMs), Born probabilities, classical Fisher information of chosen measurements and relevant quantum Fisher bounds. Specify physical parameterization, rank, identifiability and singular cases. Review maintained simulation tools as development references or optional adapters.
- W98 — Implement torch complex-tensor simulation of small quantum measurement models, feasible measurement allocation and D/A/E or Bayesian criteria where mathematically meaningful. Reuse weighted information, spectral operators and existing solvers. Distinguish achievable measurement information from quantum Fisher upper bounds.
- W99 — Simulated single-qubit and small two-qubit tomography or parameter-estimation example with finite shot budget, optional adaptive selection and realistic noise models. Evaluate reconstruction error, information, shot count and physical feasibility; compare uniform allocation and an appropriate established baseline.
- **Oracles and exit:** exact Pauli/qubit probabilities and Fisher information, PSD/trace-one density and valid POVM checks, dense independent small tomography reference, fixed-seed shot simulation. Demonstrate an end-to-end simulator-only measurement design. Physical quantum-device access is outside this phase.

### S: state-of-the-art integration (after P17, then ongoing; Scientist decision 2026-12-04, amended 2026-12-09, Issue #548)
- **Placement.** S is the last phase. Before P17 is complete, no S tasks are dispatched and no S landscape Issues are opened.
- **Components.** Exact and exchange search; approximate design algorithms; certificates; nonlinear, Bayesian and robust design; GPU kernels and solvers; analysis and REML; sequential design; and the modules of the later phases (I, P9, P7, P6, P8, P10, P11–P17).
- **Cycle per component.** (1) Review: a `[Math]` landscape Issue on the current academic theory and techniques, with open-source code, licences and what TorchOED lacks. (2) Verify: cited claims are spot-checked and any new mathematics is verified independently before use. (3) Integrate: verified improvements become ordinary tasks with exact oracles, held-out cases and same-host measurements. (4) Refresh: the review is repeated periodically as long-term maintenance.
- **Exit.** None; S continues as maintenance. Each cycle reports what was adopted, what was rejected and why.

### S research programme (Scientist decision 2026-12-16, Issue #1958)
- **Entry.** After the P16 and P17 exits and the W25 priorities (both exits met in W25). The S cycle above applies to every track; tracks start one at a time as evidence allows, not all at once.
- **Tracks and shares.** S1 performance and scalable algorithms (≈ 40 %), S2 original mathematics (≈ 30 %), S3 scientific applications (≈ 20 %), maintenance and release readiness (≈ 10 %). Shares are effort guidance, not quotas.
- **Active research questions (at most three at a time).** RQ1 information-optimal vs task-optimal data selection (P14 evidence; S2.1 with S3.4); RQ2 decision regret of loose information bounds (P16 evidence; S2.2); RQ3 certified mixed-precision and large-scale maximin (P5/P9/P11 evidence; S1.1, S1.3). Reserve: certified differentiation at degenerate optima (P12; S2.3). The Architect may re-order questions and timelines on evidence.
- **Rules.** Each question has a literature audit naming the closest prior work and the precise gap before new mathematics; pre-registered protocols, frozen same-host baselines, equal certificate tolerances, run once as-is; negative results are kept and reported with equal weight; stop after two failed attempts on the same idea, when the audit finds the result in prior work, or when a Mathematician answer fails verification twice.
- **Sequence (reporting frame, not proof deadlines).** W26 frozen same-host performance baselines and the float32 verdict; W27 literature and novelty audits for RQ1–RQ3 and the reserve, RQ2 mathematics; W28 CONSOLIDATION and hotspot work (S1.4); W29 RQ1 multi-dataset run, S3.1 pricing pilot only with a verified licence; W30 evidence consolidation and research notes for the Scientist. Weekly GPU figures are ceilings under the monthly hard stop, never new allocations.
- **Applications.** At most two pilots at a time, public data with a verified licence, CPU or single GPU; downstream metrics reported separately from OED objectives and certificates.
- **Out of scope.** P6, multi-GPU, physical labs, paid services; submission, preprints and all other publication decisions stay with the Scientist.

### S5: scientific manuscript development (Scientist decision 2026-12-16, Issue #1958)
- **Goal.** As many genuinely independent, scientifically sound short manuscripts (Letters first; AI-for-Science workshops and software papers complementary) as the verified evidence supports. Development and review happen in the public repository (Scientist decision 2026-12-23, Issue #2198); formal submission, arXiv posting, venue, authorship and fees still need explicit Scientist approval.
- **Pipeline.** (1) Registry of candidates linked to verified gates, research questions, Issues, exact commits and experiments; contributions are assessed, gates are not counted as papers. (2) Literature and novelty audit with verified bibliographic metadata and theorem/assumption comparison; a known result is revised, merged or archived, never relabelled as new. (3) Theory through the existing `[Math]` and independent-verification gate. (4) Reproducible evidence: frozen protocols, strong baselines, negative results, uncertainty, provenance; pure theory needs mathematical evidence only. (5) Short self-contained LaTeX draft with references.bib (about 6–10 internal pages as a starting point). (6) Internal review coordinated by the Architect; the Scientist reads and verifies every claim; overlapping contributions stay together (no salami slicing). (7) Venue fit from official sources (scope, length, mandatory charges, AI disclosure, preprint and authorship policy), preferring no-mandatory-fee routes; the Scientist decides.
- **Maturity.** M0 idea; M1 literature reviewed; M2 plausible distinct contribution; M3 core claims independently verified (or empirical hypotheses specified); M4 evidence complete; M5 full LaTeX draft; M6 internal and Scientist review; M7 submission-ready against verified venue requirements. Proof or numerical evidence may be N/A with a stated reason. Maturity is never inflated.
- **Storage (Scientist decision 2026-12-23, Issue #2198; supersedes the 2026-12-16 private-workspace rule).** Manuscripts live in `papers/<ID>/` of this public repository: LaTeX source, `references.bib`, the literature and novelty audit, and references to verified gates and reproducible reports (no duplicated datasets or new tooling). Drafts, audits and unpublished proofs are public by the Scientist's explicit acceptance; no confidential third-party material, credentials or unauthorised private data. `docs/PAPER_PIPELINE.md` is the registry. Manuscript work goes through ordinary SAE tasks and review; no direct pushes or self-merges.
- **Single flagship (Scientist decision 2026-12-31, relayed by the SCIENTIST DELEGATE, Issue #2399, 22:20 UTC; supersedes the manuscript-storage rule above for active work).** All stand-alone manuscripts L01–L17 are archived unchanged as internal technical reports in `report/<ID>/` (formerly `papers/<ID>/`); the only active manuscript is L18 — TorchOED: a PyTorch-native framework for certified, scalable and differentiable optimal experimental design, in `paper/`. Smaller directions serve as applications, methodological examples or supporting technical reports of L18. Submission, venue, authorship and preprints remain Scientist decisions.
- **Priorities.** RQ1 (L14/L15), RQ2 (L11), RQ3 (L03/L07/L16), reserve P12 (L01/L02); consider merging L01/L02 and L14/L15 if contributions overlap. No parallel task expansion or GPU allocation solely for S5; drafts build on completed research.

## 4. Scientist decision points (collected)

| When | Decision |
|---|---|
| W28 | PyPI token for 1.0; arXiv submission of technical report v1 |
| I3 | CRAN submission or r-universe only |
| P9 exit | whether to write a methods paper |
| P7 entry | Pyro adapter vs own implementation (after the Architect reuse decision) |
| P6 | app-store accounts and fees |
| P11–P17 entry | Architect reviews and elaborates the approved research scope, phase goals, reuse decisions and verified gates; extra hardware or paid services require a Scientist decision |
| any time | declaring the project complete; choosing a no-fee venue |

## 5. Risks and how they are handled

- **Breadth over depth.** Each phase closes only when its matrix rows are complete (Completeness rule). Unfinished rows carry over before new work starts.
- **Thin oracles in research phases (P7–P9).** Without an external reference, results are reported as OBSERVED with exact small checks, never as "beats X".
- **GPU allocation.** Any GPU, any time; NOT_RUN is recorded and retried (Scientist decisions 2026-11-26).
- **Engineer usage.** Weeks are sized for 2 tasks in flight. The Scientist can lower the batch or pause at any time.
- **Repository growth.** New directions live in extras or separate packages. Consolidation weeks prune.
