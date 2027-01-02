# L18 outline and claim–evidence map

Working title: **TorchOED: a PyTorch-native framework for certified, scalable and differentiable optimal experimental design.**
Status: M0 → M1 (outline). Evidence cut-off: `main` = `91f69e13b45d1e78a8011e478f9d62ebec3f74a6` (2027-01-01). Decision: Scientist decision 2026-12-31, relayed by the SCIENTIST DELEGATE, Issue #2399, 22:20 UTC. Venue, authorship, preprint and submission are human Scientist decisions and are not discussed here.

## 0. Rules for this map

- A row marked **E** is established theory or an established algorithm. It is cited, implemented and tested, and is never claimed as a contribution.
- A row marked **C** is a proposed contribution of the paper. It is stated only within the scope of its evidence.
- Evidence is a committed gate section (`docs/<P>_GATE.md` §n), a merge commit on `main` with its pull request, and a directory under `reports/`. Issue numbers without "PR" are task Issues.
- Certificate types are named once and used throughout:
  - **X** exact: exact (rational or integer) arithmetic on the stated instance, including exhaustive enumeration with exact comparisons; a float64 enumeration is exhaustive in the domain, not in arithmetic, and is a numerical check, not X;
  - **F** floating-point enclosed: a float64 bound with a proved rounding margin;
  - **N** numerical: a float64 bound without a proved rounding margin;
  - **P** probabilistic: holds with probability at least 1 − δ over the probes;
  - **S** conditional: certifies a finite surrogate (finite candidate set, finite scenario set or finite prior sample), not the continuum or the true prior.
- Status of a row: **SUPPORTED** (existing evidence suffices), **NARROW** (the claim must be narrowed to the stated scope), **GAP** (essential and not yet supported; §11 lists the minimal action or the omission).

## 1. Thesis

One set of torch primitives (information operators, criteria, certificates, solvers) covers exact, approximate, robust, Bayesian and structured design. Every design returned by a certificate-bearing entry point (the §4 certificate-target table, U2) carries a certificate of a stated type (§0) and names the quantity it bounds and its reference set (relaxed, integer or finite surrogate); some public solvers, e.g. `gradient_design`, return no optimality certificate. The same code runs on CPU and CUDA and is differentiable where the problem is smooth. The paper demonstrates the thesis on representative applications. It reports measured speed with its hardware and the cases where CUDA or float32 is slower, and it does not claim universal validity from numerical tests.

## 2. Sections

| § | Section | Content | Main rows |
|---|---|---|---|
| 1 | Introduction | Thesis; contributions C1–C5; scope and non-claims | — |
| 2 | Background | Information matrix, Kiefer criteria, equivalence theorem, exchange and first-order algorithms, rounding, Bayesian and maximin design | E1–E6 |
| 3 | Framework | Unified formulation; modules operators / criteria / certificates / solvers; API and dependency policy | C1 |
| 4 | Certification | Certificate types X/F/N/P/S; approximate, rounding, maximin, continuum-box and matrix-free certificates | C2.1–C2.6 |
| 5 | Differentiability | Autograd Jacobians for local design; differentiable design layers; gradient Bayesian and grid-free continuous design | C3.1–C3.4 |
| 6 | Scalability | Certified lazy scans; CPU/CUDA curves to m = 10⁶–10⁷; negative results | C4.1–C4.5 |
| 7 | Applications | A1 robust maximin; A2 sensor placement; A3 integer multi-objective fronts; A4 causal allocation; A5 data selection (negative) | A1–A5 |
| 8 | Validation protocol | External oracles; frozen held-out cases including mismatches | V1–V3 |
| 9 | Limitations | Consolidated non-claims | L1–L6 |
| 10 | Conclusion | Framework vs established theory; scope of a certificate; conditional differentiability; one measured scale result; main limitation | C1–C4, L1–L2 |
| 11 | Availability | Code, tests, evidence tree, reproduction commands | — |
| App. | Supplement | S1 scope/cut-off/notation; S2 proofs and gate references; S3 reproducibility ledger; S4 supporting/negative results; S5 archived reports index (`paper/supplement.tex`, `paper/supplement.pdf`); assembled (#2701) | — |

## 3. Established background (cited, not claimed)

| ID | Item | Implemented in / tested by |
|---|---|---|
| E1 | Kiefer–Wolfowitz equivalence theorem and D/A/I/E/Φ_q criteria for approximate designs | `docs/P3_GATE.md` §149–§150, §152; `approximate_design` (#676) |
| E2 | Fedorov / modified Fedorov exchange for exact designs | `docs/M3_FEDOROV_EXCHANGE_GATE.md`; `optimal_design`; PyDOE and AlgDesign references (capability matrix P1) |
| E3 | Frank–Wolfe with away and pairwise steps; multiplicative algorithm; mirror descent; Chambolle–Pock PDHG | `docs/P5_GATE.md` §172, §174, §220, §240 |
| E4 | Efficient rounding of approximate designs | `docs/P3_GATE.md` §151; `efficient_rounding` (#677, #680) |
| E5 | Nested Monte Carlo and PCE bounds on expected information gain; policy-based adaptive design | `docs/P7_GATE.md` §179, §196, §199 |
| E6 | Standardized maximin and minimax efficiency; Bayesian linear inverse problems | `docs/P3_GATE.md` §161–§162; `docs/P8_GATE.md` §198 |

The new-versus-established boundary for each C row in §4–§6 is recorded in its "Scope" column. Literature positioning requires verified references (U4 in §11).

## 4. Claim–evidence map: framework and certification

| ID | Claim (scoped) | Evidence | Type | Scope / limits | Status |
|---|---|---|---|---|---|
| C1 | A torch-only library with one canonical implementation per operator, criterion, certificate and solver family, with a frozen public API | `docs/MODULAR_ARCHITECTURE.md`; migration slices M1a–M6 and M3i (capability matrix P4 row; e.g. `operators/spectral.py` PR #1710 `62c14661`); `docs/API_POLICY.md`; frozen names, signatures and return keys (#874, #997, #1072); 0.11.0 candidate 146 root exports (PR #1980 `17cd34c5`) | — | Software-design claim; no external user study; `backends/` not split out | SUPPORTED |
| C2.1 | Approximate D/A/I designs on a finite candidate set return an equivalence-theorem efficiency bound | §149–§152; R `OptimalDesign` 1.0.1 `od_REX` P1–P4 ([w21-optimaldesign-refs](../reports/w21-optimaldesign-refs/)); catalogue v1: 99 problems, 93 MATCH at the 6 s limit, the other 6 MATCH at `t.max = 60`, 0 certificate violations ([i1-catalogue-grid-r](../reports/i1-catalogue-grid-r/), [i1-catalogue-grid-r-tmax60](../reports/i1-catalogue-grid-r-tmax60/)) | N, S | Finite candidate set; bound is the classical equivalence bound (E1), the contribution is its uniform return with every solver | SUPPORTED |
| C2.2 | Rounding to n runs returns a rounding-loss bound; CPU D `round_and_polish` chains an efficiency bound through 1-swap polishing | §151, §155; R `od_PUK` ε 20/20 ([w21-optimaldesign-rounding](../reports/w21-optimaldesign-rounding/)); exact example det 24 → 36 (#789) | X on tests, N in general | Rounding bound is classical (E4); polishing chain is TorchOED | SUPPORTED |
| C2.3 | Standardized maximin D/A/I designs over finite scenario sets return a ratio certificate, with a float64-enclosed version | §161–§162; §315 (D) PR #2200 `58008a85`, §317 (A) PR #2231 `356141db`, §322 (I) PR #2264 `a0bdd294`; S1-M2 A certified ratio 0.999999273764 | S, F | Finite scenario set; float64 enclosure only for the `ratio_bound_certified` key | SUPPORTED |
| C2.4 | Continuum parameter-box certificates for maximin efficiency by branch and bound | §175–§176, §234, §236, §281; P9 exit 6/6 continuum references certified (PR #1717 `b2747a89`); §281 log boxes 6/6 MATCH ([p9-box-log](../reports/p9-box-log/summary.md), PR #1977 `861494f2`) | N | One-parameter boxes on the six published Michaelis–Menten / exponential-decay cases; no general-dimension claim | NARROW |
| C2.5 | Matrix-free probabilistic D bounds and A certificates for sensor placement in linear Bayesian inverse problems | §198 (b)–(d), §228, §229; `sensor_logdet_bounds` / `sensor_gap_bound` (PR #1423 `bd91273f`); certified probe count (PR #1599 `ad3f0f4f`) | P | Linear-Gaussian model; level 1 − δ stated per call; later P8/L05 results (`f27bb284`, `401dd9b8`) are supplement only | SUPPORTED |
| C2.6 | Certified lazy sensitivity scans: the certificate and the iterates are unchanged while most candidates are skipped | §304 and §307 (A, pairwise FW) PR #2168 `54269a54`, PR #2199 `5291bf80`; §306 and §310/§311 (maximin) PR #2152 `291f4632`, PR #2187 `31775e4f` | F | Identical `efficiency_bound` and iteration count on S1-A2; speed in C4.1 | SUPPORTED |

## 5. Claim–evidence map: differentiability

| ID | Claim (scoped) | Evidence | Type | Scope / limits | Status |
|---|---|---|---|---|---|
| C3.1 | Local designs for nonlinear models from autograd Jacobians through the same approximate-design solvers | `jacobian_features`; ICAOD 1.0.2 logistic local D reproduced ([w22-local-logistic](../reports/w22-local-logistic/), #805); Michaelis–Menten vs R `OptimalDesign` ([w22-local-mm](../reports/w22-local-mm/), #796) | N | Local (linearised) designs only | SUPPORTED |
| C3.2 | Derivatives of D-, A- and I-optimal designs in three regimes: (i) smooth support (strict complementarity, independent active rank-one matrices; A/I also W ≻ 0, rank F = p): implicit derivative through `d_optimal_layer` / `linear_optimal_layer` when the float64 support test passes, detached output otherwise; (ii) a lost support point with independent equality-set matrices: one-sided derivative by a strictly convex QP (`d_optimal_directional`, caller tolerance, no certificate); (iii) dependent equality set: no directional derivative need exist | §248 (PR #1731 `9a33efff`; erratum (e) PR #2431 `c0766b50`); §252 (PR #1776 `e1a25175`; erratum (f) PR #2437 `59a7fccf`); §275 (PR #1928 `331b6764`); §278 (PR #1957 `6228eff8`); design-changing oracle §275(b)/§278(b): z = 21/142 at t = 0.1, dM₁₁/dt 0.2772366594, dM₁₂/dt 0.8227633406; at t = 0 direction + gives ẇ = (−1, −1, 2), direction − gives 0 (tests `test_d_layer_degenerate_275.py`, `test_d_directional_278.py`); plumbing test only: column-scaling demo, weights invariant, FD 8.56e-11 relative on the scalar loss (PR #1734 `0d780b8a`); entropic layers §249/§255 (PR #1741 `6fe695e1`, PR #1827 `bbcd6d4b`) | N | Float64 support test without outward rounding; no derivative at degeneracy beyond (ii), no machine-certified derivative; IFT/QP/adjoint theory classical, design-specific parts are the §248(c) finite-gap support/uniqueness test and the §275(a) counterexample (archived `report/L01/AUDIT.md`); CG adjoint 10–26× slower than Woodbury at p ≤ 30 (PR #1798 `5f5a5433`, negative) | SUPPORTED |
| C3.3 | Gradient-trained adaptive Bayesian design reproduces a published benchmark | `spce_policy_design` (§199); DAD location finding sPCE 10.839 ± 0.040 vs published 10.926 ± 0.036, MATCH under the 2-sigma rule (PR #1861 `69939bf0`) | — | One training seed; sNMC 11.586 below published 12.382; earlier runs NO MATCH (PR #1586, #1619) | NARROW |
| C3.4 | Grid-free continuous design on [−1, 1]^k with a Bernstein sensitivity bound | §166, §168 (`box_certificate` #1001, `continuous_design` #1016); OEDBench k ≤ 5, 15/15 certified, `efficiency_bound` ≥ 0.999999998983, 17.05 s (Issue #1045; PR #1048 `38f80838`, PR #1062 `71e26c80`) | N | Full quadratic models on the cube; from the {−1, 0, 1}^k start every run stops within one iteration and no value gain over the grid designs exceeds 1e-9 (0/15): the shown contribution is the certificate over all measures on the cube, not a better design; ball/simplex bounds are weaker (§9 L4) | SUPPORTED |

## 6. Claim–evidence map: scalability

| ID | Claim (scoped) | Evidence | Type | Scope / limits | Status |
|---|---|---|---|---|---|
| C4.1 | Lazy sensitivity scans reduce CPU time on the frozen S1 A cases while the returned full-scan certificate is unchanged | Version-labelled (§6, table `tab:scalability-lazy`): ad hoc 1e-9 margin, S1-A2 8.634× (AMD) / 6.775× (Intel), 2 305 iterations, identical bound; S1-A3 49.090 s vs > 300 s cap (PR #2168 `54269a54`); proved §307 margin costs 0.70–0.74× (PR #2199 `5291bf80`); ablation 0.747× (A2, overhead MISS) / 0.953× (A3) (PR #2290 `fb47992a`); scalar filter 1.199×, mean 375.78 of 10⁵ rescorings (PR #2320 `9999c164`); maximin §306 S1-M2 D 0.656× of unscreened wall (PR #2152 `291f4632`) | N, S (skip envelope: exact in exact arithmetic, F conditional under §307/§321) | Frozen S1 cases (`benchmarks/s1/`); identical float64 trajectories observed, not proved; no sublinear-runtime claim; ratios not combined across runs | SUPPORTED |
| C4.2 | Same-host CPU vs CUDA approximate designs to m = 10⁶ with agreeing certificates | A100, p = 10, float64, 5 seeds: CUDA/CPU 8.62× (D pairwise) to 32.35× (A pairwise) at m = 10⁶; 0.56–0.87× at m = 10⁴; 120/120 bounds ≥ 1 − 1e-6; max relative CUDA–CPU difference 5.479e-12 ([p5-approx-curves-gpu](../reports/p5-approx-curves-gpu/summary.md), #1119) | N | CPU baseline: 12-thread Xeon on the same VM; one GPU model per row | SUPPORTED |
| C4.3 | Certified maximin at m = 1 000 001 candidates | 60 scenarios, T4: D 34.64 s, A 109.06 s, certified; same-host 1-thread CPU 47.76 s / 136.54 s ([p3-maximin-million-cuda](../reports/p3-maximin-million-cuda/summary.md), PR #2072 `8b829a54`) | S | Two-vCPU host; CPU rows 1 thread; sub-solves moved to CPU afterwards (PR #2094) | SUPPORTED |
| C4.4 | Certified sensor placement with 10⁶ parameters | Tesla T4, float64: N = 1000 (n = 10⁶) D bracket and A certificate ([p8-sensor-1e6](../reports/p8-sensor-1e6/summary.md), PR #1579 `82972174`) | P | One instance family (N = 40 dense check: D bracket and A certificate contain the exact values; N = 1000: D bracket [79.9887, 97.7684], A `efficiency_lower` 0.998898, 841.06 s); δ = 0.05 | SUPPORTED |
| C4.5 | Negative scalability results reported with equal weight | CUDA slower: bootstrap 0.041–0.389× paired cell medians (w19-bootstrap-gpu), pseudo-Bayesian D 0.41–0.95× (#861), CUDA A maximin slower than 1-thread CPU (PR #2204), warm start slower on CUDA (PR #2162); float32: no gain or slower in most rows (PR #1779, #1801, #1942 `6b068382`, #1965 `bdde8171`; S1 1.23× D, 1.01× A, PR #2112 `e81c523a`) | — | Main text: one table; details in the supplement | SUPPORTED |

## 7. Applications (main text)

| ID | Study | Shared thesis shown | Evidence | Status |
|---|---|---|---|---|
| A1 | Robust maximin design of nonlinear models | C2.3, C2.4, C4.3 | Six reference maximin values derived in `docs/P9_GATE.md` §231(c)/§235(d) (equivalence theorem; not literature tables): finite-scenario `method="interior"` 6/6 certified and dense rescore ≥ ref − 1e-3 in 3.468–6.487 s vs 249.3–294.6 s for the default Frank–Wolfe capped at 2 000 iterations, which met the rule 2/6 (PR #1905 `cdece294`); whole-interval box brackets contain the reference 6/6 (PR #1906 `95bb0908`); ICAOD 1.0.2 reproduces the reference on 2 of the 3 Michaelis–Menten intervals (PR #1662 `28b3beca`) | SUPPORTED |
| A2 | Sensor placement for a linear Bayesian inverse problem | C2.5, C4.4 | P8 exit 2/2 (capability matrix P8 row); [p8-sensor-1e6](../reports/p8-sensor-1e6/summary.md) | SUPPORTED |
| A3 | Integer and multi-objective design fronts | C1, C2.2 | `docs/P15_GATE.md` §260(a) adaptive D–A front δ = 9.86e-4 ≤ 1e-3 and §262 cost-front gap 8.44e-3 (PR #1830 `18709aa2`); float64 enumeration of 24 310 nine-run count vectors (5 337 nonsingular, count verified in integer arithmetic): 0 dominations of computed front points at tolerance 1e-9 on normalized D/A efficiencies (numerical check, not type X; SCIENTIST DELEGATE, Issue #2399, 2027-01-01 13:56 UTC); §271 integer front bound, regression constants of `tests/test_compound_run_counts_271.py` (PR #1904 `90d1eeb7`); functions in `torchoed.solvers.compound`, not root exports | SUPPORTED |
| A4 | Causal effect allocation | C1, C2 (type S) | End-to-end three-stage workflow, 1 000 replicates, coverage 0.937–0.960 (PR #1967 `2d2fe358`, [p16-effect-workflow](../reports/p16-effect-workflow/summary.md)); certified integer allocations beat random in effect squared error, z −4.9 to −7.8 (PR #1952 `e7126aa6`) | SUPPORTED |
| A5 | Information-optimal data selection: a documented failure | Limits of the information objective | Class-quota logdet loses to stratified random on 4/4 cells ([s-rq1-stratified](../reports/s-rq1-stratified/summary.md), PR #2033 `b37ba0a0`); second backbone (all-MiniLM-L6-v2, unconstrained logdet, BANKING77 and LEDGAR) trails random by 1.0–8.4 pp, pre-registered P1 MISS 2/4 (PR #2313 `82ffe6eb`) | SUPPORTED |

Supplement only (not main text): DRO value of sample information (P13), quantum measurement design (P17), dynamical-system input design (P8 §211–§247), experimentation-platform tools (P10), industrial DOE parity (P2).

## 8. Validation protocol

| ID | Claim | Evidence | Status |
|---|---|---|---|
| V1 | External-oracle agreement on published or frozen references, with mismatches reported | PyDOE, AlgDesign, R `OptimalDesign`, skpr, FrF2, rsm, mixexp, ICAOD, PopED, gsDesign, `pwr`, idefix (capability matrix Ext column; `docs/TECH_REPORT.md` "External-oracle evidence"); R/Julia runs only through `r-oracle.yml` | SUPPORTED |
| V2 | Frozen held-out cases fixed before the related code and run once as-is | H1–H72 (`docs/TECH_REPORT.md` "Held-out record"); mismatches kept, e.g. H52, H55–H56, H64, H67, H72 (#2446) | SUPPORTED (H73–H74 frozen 2026-12-30, run once as-is ≥ 2027-01-06, #2486) |
| V3 | Independent recomputation of headline numbers at review | ARCHITECT-ACCEPT reviews on the cited pull requests | SUPPORTED |

## 9. Limitations (one paragraph each in the paper)

- L1 Type-S certificates certify the finite surrogate, not the continuum or the true prior (C2.1, C2.3, A4).
- L2 Type-P certificates hold at level 1 − δ per design and per call over independent probes; a selected design is covered by fresh probes after selection (conditional on the search history) or by a union bound over a fixed finite library; reused probes without such control have no guarantee; two calls at δ = 0.05 hold jointly with probability ≥ 0.90, not 0.95; the selection-coverage miss rates are a low-probe diagnostic, not a violation of the bound (`reports/p8-l05-selection-coverage/`; SCIENTIST DELEGATE, Issue #2399, 2027-01-01 15:54 UTC).
- L3 Speed-ups depend on problem size and hardware; CUDA is slower below m ≈ 10⁵ and in several solver phases (C4.5).
- L4 The grid-free cube benchmark shows certificate verification, not off-grid gain: for its symmetric full quadratic D/A/I cases the ternary grid attains the cube optimum (sign-flip averaging and ternary moment argument; explanatory, not a contribution; SCIENTIST DELEGATE, Issue #2399, 2027-01-01 14:54 UTC). Grid-free ball certificates are loose (D efficiency bounds 0.151–0.180 at depth 3 for k = 2–5, 0.034 at depth 2 for k = 6, [i1-catalogue-ball-cert](../reports/i1-catalogue-ball-cert/)).
- L5 Information-optimal data selection does not beat random subsets on the tested language benchmarks (A5).
- L6 Several defaults stop at `max_iter` below the target certificate (H64, H67; #944, #978). On the maximin Frank–Wolfe and `kiefer_design` paths the returned bound is evaluated at the returned design; a bound below the target means the target is not certified, not that the efficiency is below it; the entropic-layer `efficiency_bound` is an exact-optimiser formula, not a finite-iterate bound (§5; SCIENTIST DELEGATE, Issue #2399, 2027-01-02 00:56 UTC).

## 10. Availability

Repository `JohnnyZPiggy/TorchOED` (MIT) at the evidence cut-off, which fixes every file by its Git commit; `src/`, `tests/`, `examples/`, `docs/` and `reports/` are unchanged after it. `reports/<name>/` holds each experiment's script, raw results and summary (hardware recorded for timing rows); `report/` archives the earlier stand-alone technical reports (index `report/README.md`). Reproduction: `pip install -e ".[test]"`, `pytest -q`; CI matrix and R oracle workflow as stated in §11 of the draft. The cut-off fixes archived numbers and sources; a stored result is reproduced only with its recorded library commit and driver revision (they may differ; P8 sensor: library `86635789`, driver merged in `82972174`), environment, arguments, inputs, seeds and a fresh output directory; a rerun with the cut-off library is a new-version check (SCIENTIST DELEGATE, Issue #2399, 2027-01-02 03:49 UTC).

## 11. Unresolved essentials

| ID | Gap | Minimal action | Default if not resolved |
|---|---|---|---|
| U1 | Timing against another solver at equal certificate tolerance. R `OptimalDesign` agreement (C2.1) is on values only | Omitted by scope; no external timing ranking (SCIENTIST DELEGATE, Issue #2399, 2027-01-01 00:54 UTC). External value agreement (C2.1, V1) and internal matched CPU/CUDA performance (C4.2) are reported separately, with their limitations and source versions | Values only; no speed claim against other software |
| U2 | Single table of certificate types per public solver (which of X/F/N/P/S each returns) | Derive from the return keys frozen by #1072 and the gates; no new experiment | Resolved in §4 (`paper/sections/certification.tex`, table `tab:certification-targets`): bounded quantity, reference set, type and condition per key, including value enclosure vs optimality certificate (SCIENTIST DELEGATE, Issue #2399, 2027-01-01 02:54 UTC) |
| U3 | Fixed evidence cut-off for every number | Use the cut-off above; any later merge updates this map first | — |
| U4 | Literature positioning with verified references (OED software and theory) | Bibliography built only from references already in `report/*/` bibliographies and verified entries; no invented references | Resolved in §2 (`paper/sections/background.tex`, `paper/references.bib`): entries copied from `report/*/references.bib` plus the versioned OptimalDesign 1.0.1 manual entry; REX and `od_REX` `eff.best` / `od_KL` acknowledged as prior efficiency-returning software, four-case same-weight cross-evaluation only (SCIENTIST DELEGATE, Issue #2399, 2027-01-01 16:56 UTC); comparisons without a verified reference omitted |
| U5 | GPU rows come from different GPU models (A100, L4, T4) | State the model per row; no cross-model ranking | — |

## 12. Drafting order

§3 Framework → §4 Certification (with U2) → §6 Scalability → §7 Applications A1–A5 → §5 Differentiability → §8 Validation → §9 Limitations → §2 Background → §1 Introduction → §10. Scope rule for §1, §2 and §5 (SCIENTIST DELEGATE, Issue #2399, 2027-01-02 01:55 UTC): finite-scenario Fisher-mean and maximin certificates refer only to their supplied surrogate; the adaptive EIG policy (C3.3) is evaluated by Monte Carlo estimates of the sPCE/sNMC bound expectations and carries no design-optimality certificate; the DAD benchmark is cited from Foster et al., ICML 2021, PMLR 139:3384–3395. Each section is posted as fenced text on its own Issue and committed byte-identically to `paper/`.

Drafted: §1 Introduction (`paper/sections/introduction.tex`), §2 Background (`paper/sections/background.tex`, bibliography `paper/references.bib`), §3 Framework (`paper/sections/framework.tex`), §4 Certification (`paper/sections/certification.tex`), §6 Scalability (`paper/sections/scalability.tex`), §7 Applications (`paper/sections/applications.tex`), §5 Differentiability (`paper/sections/differentiability.tex`), §8 Validation protocol (`paper/sections/validation.tex`), §9 Limitations (`paper/sections/limitations.tex`), §10 Conclusion (`paper/sections/conclusion.tex`), §11 Availability (`paper/sections/availability.tex`), all built by `paper/main.tex`; abstract in `paper/main.tex` (reader-facing synthesis, SCIENTIST DELEGATE, Issue #2399, 2027-01-02 04:49 UTC).

Whole-draft consistency pass (#2687, done): C4 in §1 reports the measured certificate types, target-attainment status and negative results per study instead of a blanket target-attainment claim; the sensor A solves stop at `max_iter` = 2000 with gaps 1.618e-7 (N = 40) and 1.665e-7 (N = 1000) above the stopping threshold 1e-8 (tol · max(1, value), value < 1), and their probabilistic efficiency bounds 0.99906 and 0.99890 at δ = 0.05 stay distinct from the gap tolerance and the relaxed reference (SCIENTIST DELEGATE, Issue #2399, 2027-01-02 02:54 UTC); the §1 roadmap sentence gains §10; §10 separates the evidence cut-off from version-aware historical replay (SCIENTIST DELEGATE, Issue #2399, 2027-01-02 03:49 UTC).
