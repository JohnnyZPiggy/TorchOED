# TorchOED living technical report

## Scope and the four signatures

TorchOED provides a PyTorch-native engine for exact experimental design and analysis, with industrial design structures and a local Studio workflow. This seed describes merged methods and evidence, including failures; it does not claim that every planned capability is implemented. The [VISION](VISION.md#four-signatures-what-makes-it-more-than-another-doe-package) names the four signatures: **Certified designs everywhere**, **Autograd-native model-based design**, **GPU scale**, and **Differentiable and composable**. Their implementation and open evidence are tracked in the [capability matrix](CAPABILITY_MATRIX.md); the P2.5 published-example signature is recorded there as **not shown**.

## Methods

- Exchange search and criteria: deterministic variable-neighbourhood exchange, low-rank scores and bounded workspace ([search gate §1–§3](M3B2_K2_SEARCH_GATE.md), [D/A/I gate §1–§3](W1_GENERIC_CRITERIA_GATE.md)); nominal model Jacobians and ask/tell augmentation ([model gate §1–§2](P15_MODEL_GATE.md)).
- Certificates: candidate-set efficiency floors and numerical local-search labels ([D/A/I gate §4–§4b](W1_GENERIC_CRITERIA_GATE.md#4-certified-efficiency-lower-bound-proved)); structure-specific bounds ([P2 gate §22–§26](P2_GATE.md#22-efficiency-floors-for-blocked-and-split-plot-designs-w9-b3-part-1)).
- Structured designs: blocks/split plots ([P2 gate §1–§26](P2_GATE.md)), fractional factorials and response surfaces (§28–§44), mixtures (§45–§60, §126–§127), covariates/compound/alias criteria (§62–§78), space filling (§83–§92), nested/strip designs (§102–§122), and orthogonal/covering arrays (§128–§135), all in the same [P2 gate](P2_GATE.md).
- Bayesian and model-robust designs: optional-term priors and weighted model objectives ([P2 gate §93–§98](P2_GATE.md#93-if-possible-terms-bayesian-d-and-i-w14-b1)); these are the gate's specified linear-model constructions.
- Power and comparison: noncentral tests, effect-group power and simulated GLM power ([P2 gate §11, §19–§20, §56–§58, §99–§101, §111–§118](P2_GATE.md)).
- Analysis: least squares (§123–§125), random-intercept REML (§136–§138), prediction (§139, §146–§148), desirability (§140–§142), residual bootstrap and batched fits (§143–§145), as specified in the [P2 gate](P2_GATE.md#123-least-squares-analysis-w17-g1-p25).
- Studio: design and analysis workflows call the library; [design workflow PR](https://github.com/JohnnyZPiggy/TorchOED/pull/626), [analysis PR](https://github.com/JohnnyZPiggy/TorchOED/pull/628), [REML profile PR](https://github.com/JohnnyZPiggy/TorchOED/pull/650), and [grouped ANOVA fix](https://github.com/JohnnyZPiggy/TorchOED/pull/659). Statistical contracts are the analysis gate sections above; live hosting remains scheduled for P4 in the [matrix](CAPABILITY_MATRIX.md).
- Approximate designs and rounding (P3): `approximate_design` computes D-, A- and I-optimal weights on a finite candidate set by pairwise Frank–Wolfe with exact line search, and `efficient_rounding` rounds weights to n runs by the Pukelsheim–Rieder rule ([P3 gate §149–§152](P3_GATE.md)).

## Certificate statements

The normative statements and proofs remain in the gates:

- [D/A/I §4](W1_GENERIC_CRITERIA_GATE.md#4-certified-efficiency-lower-bound-proved): D floor `p/(n·max_j G_jj)` and L-efficiency floor `tr(B M⁻¹)/(n·max_j Q_jj)`, against the approximate optimum on the candidate set and hence the best exact design.
- [D/A/I §4b](W1_GENERIC_CRITERIA_GATE.md#4b-dual-approximate-design-efficiency-floor--week-3-w2-proved): valid dual bounds at any positive-definite normalized moment matrix; the returned floor keeps the maximum of the current and dual bounds. This bounds efficiency, not equality with a global optimum.
- [P2 §22–§26, §65–§66](P2_GATE.md): the structure, augmentation and compound-criterion statements apply with their stated feasible-set restrictions.
- [Model gate §1–§2](P15_MODEL_GATE.md): Jacobian-based certificates concern the linearized problem at the nominal parameters; ask/tell bounds concern the full augmented design conditional on fixed runs.
- [Exchange gate §3](M3_FEDOROV_EXCHANGE_GATE.md#3-monotonicity-stopping-and-certificate-scope): numerical local labels are not rigorous universal floating-point proofs or global-optimality claims. The [published-design evaluation](../reports/w16-signature/) retains fixed D `NOT_CERTIFIED` alongside a dual efficiency floor.
- [P3 §149 and §151](P3_GATE.md): approximate-design efficiency lower bounds `p / max_i d_i(w)` (D) and `Φ_B(w) / max_i s_i(w)` (A, I) relative to the approximate optimum on the candidate set, hence relative to every exact design on it; rounding returns `ε = min_{i ∈ S} c_i / (n w_i)` with efficiency of `c/n` relative to `w` at least `ε`.

## External-oracle evidence

Each row identifies a published example or a separately recorded comparison, without increasing the historical published-match count. Original and later authorized verdicts are distinguished. Package versions and exact calls are in the linked reports; R is a development oracle only.

| Published example | Reference (package, version) | Quantity | Verdict | Report |
|---|---|---|---|---|
| Federov Rd D | AlgDesign 1.2.1.2 | Shared logdet | MATCH | [W12](../reports/w12-published/) |
| Federov Rd A | AlgDesign 1.2.1.2 | Shared inverse trace | NO MATCH | [W12](../reports/w12-published/), [floor evaluation](../reports/w16-signature/) |
| Federov Rd I | AlgDesign 1.2.1.2 | Shared integrated variance | MATCH | [W12](../reports/w12-published/) |
| SLD(3,2) | mixexp 1.2.7.1 | Sorted coordinates | MATCH | [W11](../reports/w11-mixlat/), [source audit](../reports/w12-published/) |
| SLD(4,3) | mixexp 1.2.7.1 | Sorted coordinates | MATCH | [W11](../reports/w11-mixlat/) |
| SCD(3) | mixexp 1.2.7.1 | Sorted coordinates | MATCH | [W11](../reports/w11-mixlat/) |
| SCD(5) | mixexp 1.2.7.1 | Sorted coordinates | MATCH | [W11](../reports/w11-mixlat/) |
| SCD(12) | mixexp 1.2.7.1 | Sorted coordinates | Initial NR; later MATCH | [W12](../reports/w12-published/), [W13](../reports/w13-published/) |
| Xvert Rd vertices and edge centroids | mixexp 1.2.7.1 | Hausdorff coordinates | Initial NR; later NO MATCH | [W12](../reports/w12-published/), [W13](../reports/w13-published/) |
| pb(8) | FrF2 2.3-5 | Exact Gram | Initial NR; later MATCH | [W12](../reports/w12-published/), [W13](../reports/w13-published/) |
| pb(40) | FrF2 2.3-5 | Exact Gram | Initial NR; later MATCH | [W12](../reports/w12-published/), [W13](../reports/w13-published/) |
| Inscribed CCD Rd | rsm 2.10.6 | Coded quadratic logdet | MATCH | [W12](../reports/w12-published/) |
| gen_design Rd split plot | skpr 1.9.2 | Shared GLS logdet | PASS, equal | [W8](../reports/w8-skpr/) |
| Split-plot I comparison | skpr 1.9.2 | Shared I | NOT_RUN | [W9](../reports/w9-skpr-i/) |
| FrF2 catalogue and PB constructors | FrF2 2.3.5 / DoE.base 1.2.5 | WLP and Gram | Catalogue 22/22 under amended contract; original 7/22; PB 3/3 MATCH | [W10](../reports/w10-rref/) |
| Definitive screening, six factors | daewr 1.2-11 | Shape and second-order diagnostics | MATCH | [W10](../reports/w10-dsd/) |
| Definitive screening, seven factors | daewr 1.2-11 | Shape and second-order diagnostics | NO MATCH | [W10](../reports/w10-dsd/) |
| CCD A constructor reference | rsm 2.10.6 | Coded coordinates, blocks, axial distances | Frozen reference recorded; C2 comparison in merged PR | [W10](../reports/w10-rref/), [PR](https://github.com/JohnnyZPiggy/TorchOED/pull/259) |
| CCD B constructor reference | rsm 2.10.6 | Coded coordinates, blocks, axial distances | Frozen reference recorded; C2 comparison in merged PR | [W10](../reports/w10-rref/), [PR](https://github.com/JohnnyZPiggy/TorchOED/pull/259) |
| CCD C constructor reference | rsm 2.10.6 | Coded coordinates, blocks, axial distances | Frozen reference recorded; C2 comparison in merged PR | [W10](../reports/w10-rref/), [PR](https://github.com/JohnnyZPiggy/TorchOED/pull/259) |
| BBD, three factors | rsm 2.10.6 | Coordinates and shape | MATCH in C2 implementation; reference retained | [W10](../reports/w10-rref/), [PR](https://github.com/JohnnyZPiggy/TorchOED/pull/259) |
| BBD, five factors | rsm 2.10.6 | Coordinates and shape | MATCH in C2 implementation; reference retained | [W10](../reports/w10-rref/), [PR](https://github.com/JohnnyZPiggy/TorchOED/pull/259) |
| BBD, six factors | rsm 2.10.6 | Coordinates and shape | Frozen reference recorded | [W10](../reports/w10-rref/) |
| BBD, seven factors | rsm 2.10.6 | Coordinates and shape | Frozen reference recorded | [W10](../reports/w10-rref/) |
| Mixture vertices R1/R3 | mixexp 1.2.7.1 | Coordinates at original tolerance | NO MATCH | [W11](../reports/w11-mixref/) |
| Mixture D | AlgDesign 1.2.1.2 | Shared D | MATCH | [W11](../reports/w11-mixref/) |
| Mixture A | AlgDesign 1.2.1.2 / exhaustive | Shared inverse trace | MATCH | [W11](../reports/w11-mixai/) |
| Mixture I | AlgDesign 1.2.1.2 / exhaustive | Shared integrated variance | MATCH | [W11](../reports/w11-mixai/) |
| Mixture-process D | AlgDesign 1.2.1.2 | Shared logdet | MATCH | [W11](../reports/w11-mixproc/) |
| Mixture-process A | AlgDesign 1.2.1.2 | Shared inverse trace | MATCH | [W11](../reports/w11-mixproc/) |
| Mixture-process I | AlgDesign 1.2.1.2 | Shared integrated variance | TorchOED better | [W11](../reports/w11-mixproc/) |
| Nested-block external probe | skpr 1.9.2 | GLS objective | NOT_RUN, reference errors | [W11](../reports/w11-skpr/) |
| Adjusted covariate design | skpr 1.9.2 / exhaustive | Shared adjusted information | Exhaustive MATCH; skpr NOT_RUN | [W11](../reports/w11-covext/) |
| Alias-penalized design | skpr 1.9.2 / exhaustive | Determinant and alias trace | Initial call error; corrected MATCH | [W11](../reports/w11-aliasext/) |
| maximinLHS Rd | lhs 1.3.0 | Shared phi15 | TorchOED better | [W13](../reports/w13-spacefill-ext/) |
| MaxProLHD Rd | MaxPro 4.1-2 | Shared psi | TorchOED better | [W13](../reports/w13-spacefill-ext/) |
| discrepancyCriteria Rd | DiceDesign 1.10 | Shared CD2 | MATCH | [W13](../reports/w13-spacefill-ext/) |
| Separate space-filling quality comparison | lhs 1.3.0 / MaxPro 4.1-2 | phi15 / psi | Maximin better; MaxPro NO MATCH | [W13](../reports/w13-spacefill-ext/) |
| sp Rd normal-target example | support 0.1.7 | Support design | NOT_RUN; not comparable to frozen FFF region | [W13](../reports/w13-fff-ext/) |
| DuMouchel–Jones optional terms | Published paper, full text inaccessible | Verbatim example | NR | [W14](../reports/w14-paper-ext/) |
| Li–Nachtsheim model robustness | Published paper, full text inaccessible | Verbatim example | NR | [W14](../reports/w14-paper-ext/) |
| eval_design Rd simple | skpr 1.9.2 | Power | MATCH | [W14](../reports/w14-skpr-rd/) |
| eval_design Rd coffee | skpr 1.9.2 | Joint effect power | MATCH | [W14](../reports/w14-skpr-rd/) |
| Separate D8/D12/D16 power comparison | skpr 1.9.2 | Power | NO MATCH at frozen tolerance | [W14](../reports/w14-skpr-power/) |
| FrF2 Rd blocked RD1 | FrF2 2.3-5 | WLP/confounding | Reference RECORDED, no search verdict in freeze | [W15](../reports/w15-frf2-ext/) |
| FrF2 MA1–MA3, BL1, BL3 | FrF2 2.3-5 | WLP/confounding | Reference RECORDED, no search verdict in freeze | [W15](../reports/w15-frf2-ext/) |
| FrF2 BL2 | FrF2 2.3-5 | Block confounding | NOT_RUN, no adequate blocked design | [W15](../reports/w15-frf2-ext/) |
| Nested split-plot SS1 | skpr 1.9.2 / exhaustive | Shared GLS determinant | MATCH | [W15](../reports/w15-skpr-ssp/) |
| Published nested split-plot SS2 | skpr 1.9.2 | Shared GLS determinant | MATCH | [W15](../reports/w15-skpr-ssp/) |
| Binomial Monte Carlo RD1 | skpr 1.9.2 | Coefficient powers | Initial NOT_RUN; authorized RD1b NO MATCH | [RD1](../reports/w15-glmpower-rd1/), [RD1b](../reports/w15-glmpower-rd1b/) |
| Poisson Monte Carlo RD2 | skpr 1.9.2 / mbest 0.6.1 | Coefficient powers | Initial NOT_RUN; authorized RD2b MATCH | [RD2](../reports/w15-glmpower-rd2/), [RD2b](../reports/w15-glmpower-rd2b/) |
| warpbreaks least squares | R 4.5.2 stats lm/anova | Fit, diagnostics, grouped ANOVA | MATCH | [W17](../reports/w17-lm-published/) |
| ChemReact least squares | R 4.5.2 / rsm 2.10.6 | Fit, diagnostics, ANOVA | Frozen positional NO MATCH; authorized R-order MATCH | [W17](../reports/w17-lm-published/) |
| Oats REML reuse check | lme4 2.1-0 / lmerTest 3.2-1 | Exact EMS vs optimized R | Fixed/logLik agree; other groups exceed original tolerance | [W17](../reports/w17-reml-check/) |
| Strip REML reuse check | lme4 2.1-0 / lmerTest 3.2-1 | Exact EMS vs optimized R | Fixed/logLik agree; other groups exceed original tolerance | [W17](../reports/w17-reml-check/) |
| REML optional-package reuse | PyStatistics 7.0.0 | Oats/strip fit quantities | BUILD; comparisons NOT_RUN, installation failed | [W17](../reports/w17-reml-check/) |
| Non-box Xvert R1 | mixexp 1.2.7.1 / Fraction | Vertices under frozen tolerances | MATCH | [W17](../reports/w17-xvert-conmx/) |
| Non-box Xvert R2 | mixexp 1.2.7.1 / Fraction | Vertices under frozen tolerances | MATCH | [W17](../reports/w17-xvert-conmx/) |
| OA C1, binary factors | DoE.base 1.2-5 | Run count, strength, A3 | MATCH | [W17](../reports/w17-oa-design/) |
| OA C2, binary factors | DoE.base 1.2-5 | Run count, strength, A3 | MATCH | [W17](../reports/w17-oa-design/) |
| OA C3, binary factors | DoE.base 1.2-5 | Run count, strength, A3 | MATCH | [W17](../reports/w17-oa-design/) |
| OA C4, ternary factors | DoE.base 1.2-5 | Run count, strength, A3 | MATCH | [W17](../reports/w17-oa-design/) |
| OA C5, ternary factors | DoE.base 1.2-5 | Run count, strength, A3 | MATCH | [W17](../reports/w17-oa-design/) |
| OA C6, quaternary factors | DoE.base 1.2-5 | Run count, strength, A3 | MATCH | [W17](../reports/w17-oa-design/) |
| OA C7, five-level factors | DoE.base 1.2-5 | Run count, strength, A3 | MATCH | [W17](../reports/w17-oa-design/) |
| OA C8, mixed levels | DoE.base 1.2-5 | Run count, strength, A3 | MATCH | [W17](../reports/w17-oa-design/) |
| Covering-array best-known snapshot | CAs 0.24-3 / caverify 0.3.0 | Coverage and size ratio | 99/99 covered; max ratio 2.81, not equality with best-known sizes | [W17](../reports/w17-ca-bestknown/) |
| warpbreaks prediction | R 4.5.2 stats predict.lm | Fit, SE, interval ends | MATCH | [W18](../reports/w18-predict/) |
| ChemReact prediction | R 4.5.2 / rsm 2.10.6 | Fit, SE, interval ends | MATCH | [W18](../reports/w18-predict/) |
| Conversion/activity desirability | desirability 2.1 | Individual/overall values and maximizer | PASS; no global-optimality claim | [W18](../reports/w18-desirability/) |
| stackloss residual bootstrap | R 4.5.2 stats | Frozen-index replicates/intervals | R consistency PASS; Torch comparison in implementation PR | [references](../reports/w19-bootstrap-refs/), [PR](https://github.com/JohnnyZPiggy/TorchOED/pull/624) |
| ChemReact residual bootstrap | R 4.5.2 / rsm 2.10.6 | Frozen-index replicates/intervals | R consistency PASS; Torch comparison in implementation PR | [references](../reports/w19-bootstrap-refs/), [PR](https://github.com/JohnnyZPiggy/TorchOED/pull/624) |
| Oats population prediction | lme4 2.1-0 / lmerTest 3.2-1 / nlme 3.1-168 | Contest estimates/SE/df/CI | Frozen R values; direct-library/exact checks in implementation PR | [references](../reports/w19-reml-predict-refs/), [PR](https://github.com/JohnnyZPiggy/TorchOED/pull/643) |
| OptimalDesign P1–P4 approximate D, A, I | OptimalDesign 1.0.1 (`od_REX`) | Efficiency relative to R; certificate | ≥ 1 − 1e-8; certificate ≥ 1 − 1e-9 | [references](../reports/w21-optimaldesign-refs/), [PR](https://github.com/JohnnyZPiggy/TorchOED/pull/678) |
| Efficient rounding, 5 weight vectors × 4 n | OptimalDesign 1.0.1 (`od_PUK`) | ε relative to the exhaustive maximum | 20 PASS; counts differ only where ε ties | [references](../reports/w21-optimaldesign-rounding/) |

## Held-out record H1–H68

Rows retain the frozen report's wording and distinguish local checks from unavailable references. H1–H8 include both the original W3 verdict and the separate W4 record; their restart counts differ, so quality comparisons across those runs are not comparable. H39 and H31–H32 retain failed initial references alongside authorized completions. H52 is not re-judged after the fix. No held-out call was executed to prepare this report.

| Case | Week | What | Verdict as recorded | Report |
|---|---|---|---|---|
| H1 | W3; W4 | Grid quadratic D/A/I | W3 quality PASS, D time PASS, A/I time FAIL; W4 time PASS, quality vs W3 not comparable | [W3](../reports/w3-heldout/final/), [W4](../reports/w4-heldout/) |
| H2 | W3; W4 | Mixed-factor D/I | W3 quality PASS, time N/A; W4 quality vs W3 not comparable | [W3](../reports/w3-heldout/final/), [W4](../reports/w4-heldout/) |
| H3 | W3; W4 | Constrained quadratic D/A/I | W3 quality PASS, time FAIL; W4 time PASS, quality vs W3 not comparable | [W3](../reports/w3-heldout/final/), [W4](../reports/w4-heldout/) |
| H4 | W3; W4 | Random interaction D | W3 quality PASS, time N/A; W4 quality vs W3 not comparable | [W3](../reports/w3-heldout/final/), [W4](../reports/w4-heldout/) |
| H5 | W3; W4 | Larger grid D | W3 quality PASS, time PASS; W4 time PASS, quality vs W3 not comparable | [W3](../reports/w3-heldout/final/), [W4](../reports/w4-heldout/) |
| H6 | W3; W4 | Fixed-run augmentation D/I | W3 quality PASS, time N/A; W4 quality vs W3 not comparable | [W3](../reports/w3-heldout/final/), [W4](../reports/w4-heldout/) |
| H7 | W3; W4 | Mixed-factor I/D | W3 quality PASS, time N/A; W4 quality vs W3 not comparable | [W3](../reports/w3-heldout/final/), [W4](../reports/w4-heldout/) |
| H8 | W3; W4 | Random quadratic D/A/I | W3 quality PASS, D time PASS, A/I time FAIL; W4 D time PASS, A/I time FAIL, quality vs W3 not comparable | [W3](../reports/w3-heldout/final/), [W4](../reports/w4-heldout/) |
| H9 | W5 | Nominal nonlinear D/I | Oracle PASS; measurement only | [W5](../reports/w5-heldout/) |
| H10 | W5 | Nominal nonlinear D/A | Oracle PASS; measurement only | [W5](../reports/w5-heldout/) |
| H11 | W6 | Fixed blocks | PASS | [W6](../reports/w6-heldout/) |
| H12 | W6 | Definitive screening | PASS | [W6](../reports/w6-heldout/) |
| H13 | W6 | Design diagnostics | PASS | [W6](../reports/w6-heldout/) |
| H14 | W7 | Split-plot D | PASS; skpr NOT_RUN | [W7](../reports/w7-heldout/) |
| H15 | W7 | Mixture D | PASS | [W7](../reports/w7-heldout/) |
| H16 | W7 | Power | PASS | [W7](../reports/w7-heldout/) |
| H17 | W8 | Split-plot D | PASS | [W8](../reports/w8-heldout/) |
| H18 | W8 | Mixture D | PASS | [W8](../reports/w8-heldout/) |
| H19 | W9 | Blocked I | PASS local; reference NOT_RUN | [W9](../reports/w9-heldout/) |
| H20 | W9 | Split-plot A | PASS local; reference NOT_RUN | [W9](../reports/w9-heldout/) |
| H21 | W10 | Fractional factorial | PASS local; reference NOT_RUN | [W10](../reports/w10-heldout/) |
| H22 | W10 | Blocked CCD | PASS/PASS local and R oracles | [W10](../reports/w10-heldout/) |
| H23 | W10 | Box–Behnken | PASS/PASS local and R oracles | [W10](../reports/w10-heldout/) |
| H24 | W11 | Box-constrained mixture vertices | Fraction PASS; coordinates NO MATCH at 1e-12 | [W11](../reports/w11-heldout/) |
| H25 | W11 | Mixture D | Shared D agrees; reference floor recorded | [W11](../reports/w11-heldout/) |
| H26 | W11 | Nested blocks/split plot D | Local oracles PASS; skpr NOT_RUN | [W11](../reports/w11-heldout/) |
| H27 | W11 | Mixture-process D | MATCH | [W11](../reports/w11-heldout2/) |
| H28 | W11 | Covariates A | MATCH | [W11](../reports/w11-heldout2/) |
| H29 | W11 | Alias-penalized design | MATCH | [W11](../reports/w11-heldout2/) |
| H30 | W12 | Exact A multiset | MATCH | [W12](../reports/w12-heldout/) |
| H31 | W12 | PB orthogonality and triple histogram | Initial R NOT_RUN; authorized completion MATCH | [W12](../reports/w12-heldout/) |
| H32 | W12 | Blocked D | Initial R NOT_RUN; authorized completion NO MATCH | [W12](../reports/w12-heldout/) |
| H33 | W13 | Maximin LHS | MATCH | [W13](../reports/w13-heldout/) |
| H34 | W13 | MaxPro LHS | MATCH or TorchOED better | [W13](../reports/w13-heldout/) |
| H35 | W13 | Uniform LHS discrepancy | MATCH | [W13](../reports/w13-heldout/) |
| H36 | W14 | Bayesian optional-term D | MATCH | [W14](../reports/w14-heldout/) |
| H37 | W14 | Bayesian I | MATCH | [W14](../reports/w14-heldout/) |
| H38 | W14 | Model-robust D | MATCH | [W14](../reports/w14-heldout/) |
| H39 | W14 | Constrained FFF | Initial R NOT_RUN; authorized completion MATCH or TorchOED better | [W14](../reports/w14-heldout/), [completion](../reports/w14-heldout/h39-r/) |
| H40 | W15 | Split-split-plot D | MATCH | [W15](../reports/w15-heldout/) |
| H41 | W15 | Strip-plot D | MATCH | [W15](../reports/w15-heldout/) |
| H42 | W15 | Minimum aberration WLP | MATCH | [W15](../reports/w15-heldout/) |
| H43 | W16 | Blocked minimum aberration | MATCH | [W16](../reports/w16-heldout/) |
| H44 | W16 | Poisson GLM power | MATCH | [W16](../reports/w16-heldout/) |
| H45 | W16 | Strip-plot A | MATCH | [W16](../reports/w16-heldout/) |
| H46 | W17 | npk least squares | MATCH | [W17](../reports/w17-heldout/) |
| H47 | W17 | Mixed-level OA | MATCH | [W17](../reports/w17-heldout/) |
| H48 | W17 | Constrained mixture | MATCH | [W17](../reports/w17-heldout/) |
| H49 | W18 | cake REML | MATCH | [W18](../reports/w18-heldout/) |
| H50 | W18 | stackloss prediction | MATCH | [W18](../reports/w18-heldout/) |
| H51 | W18 | Desirability optimum | MATCH | [W18](../reports/w18-heldout/) |
| H52 | W19 | ToothGrowth Studio fit | NO MATCH | [W19](../reports/w19-heldout/) |
| H53 | W19 | PlantGrowth Studio profile | MATCH | [W19](../reports/w19-heldout/) |
| H54 | W19 | cars residual bootstrap | MATCH | [W19](../reports/w19-heldout/) |
| H55 | W20 | chickwts Studio fit | NO MATCH | [W20](../reports/w20-heldout/) |
| H56 | W20 | OrchardSprays Studio Latin square | NO MATCH | [W20](../reports/w20-heldout/) |
| H57 | W21 | Approximate D vs R `od_REX` | MATCH (1.000000000000004) | [W21](../reports/w21-heldout/summary.md) |
| H58 | W21 | Approximate A vs R `od_REX` | MATCH (1.000000000014615) | [W21](../reports/w21-heldout/summary.md) |
| H59 | W21 | Approximate I vs R `od_REX` | MATCH (1.0000000000000004) | [W21](../reports/w21-heldout/summary.md) |
| H60 | W22 | Local nonlinear D vs R `od_REX` | MATCH (1.0) | [W22](../reports/w22-heldout/summary.md) |
| H61 | W22 | Local nonlinear D vs R `od_REX` | MATCH (0.9999999999999998) | [W22](../reports/w22-heldout/summary.md) |
| H62 | W22 | Shared-prior D vs exact oracle | MATCH (1.0) | [W22](../reports/w22-heldout/summary.md) |
| H63 | W23 | `approximate_design(F, "D")` | MATCH (1.0000000000000000) | [W23](../reports/w23-heldout/summary.md) |
| H64 | W23 | `maximin_design(F, "D")` | NO_MATCH (0.99999881 at `max_iter` 10 000) | [W23](../reports/w23-heldout/summary.md) |
| H65 | W23 | `maximin_design(F, "A")` | MATCH (0.9999999999999561) | [W23](../reports/w23-heldout/summary.md) |
| H66 | W24 | `e_optimal_design(F, method="adaptive")` | MATCH (0.9999483793; cert 0.9999000033) | [W24](../reports/w24-heldout/summary.md) |
| H67 | W24 | `kiefer_design(F, -0.5)` | NO_MATCH (0.9999966645 at `max_iter` 100 000) | [W24](../reports/w24-heldout/summary.md) |
| H68 | W24 | `maximin_design(F, "D")` | MATCH (0.9999998757; cert 0.9999990254) | [W24](../reports/w24-heldout/summary.md) |

Running total through Week 24: 68 frozen cases recorded (`H1–H68`); Weeks 21–24 (`H57–H68`) record 10/12 `MATCH` and 2/12 `NO_MATCH` (`H64`, `H67`), with W24 at 2/3 `MATCH` (#1298, PR #1972).

## GPU measurements

Times below are seconds, CPU/CUDA measured on the same host within each row. Single-call exchange timings and seed medians are identified separately; no ratio combines hosts or source versions. Exact source/runtime, warmups, synchronization, transfers, errors and cleanup are retained in each report. These historical measurements do not promise speed on today's source or arbitrary devices.

| Workload / host | Size | Same-host CPU / CUDA seconds or result | Report |
|---|---|---|---|
| D exchange, Tesla T4, W5 run 2, single call | k=3; m=1000 / 10000 / 100000; n=2p | 0.683756 / 1.023741; 7.396111 / 4.611441; 685.184348 / 55.065779 | [W5 run 2](../reports/w5-crossover/run2-summary.md) |
| D exchange, Tesla T4, W5 run 2, single call | k=5; m=1000 / 10000 / 100000; n=2p | 0.811538 / 1.723951; 40.707822 / 9.194157; CPU TIMEOUT / 187.721388 | [W5 run 2](../reports/w5-crossover/run2-summary.md) |
| G0 D probe, A100, single call | k=3, m=1000, n=2p | 0.700645 / 0.986782 | [G0](../reports/g0-probe/) |
| G1 D, A100, single calls | k=3/5/7; m=1000,10000; k=3 m=100000; n=2p | Every completed pair tabulated in report; CUDA wins k=5,m=10000 at 1.67x and k=3,m=100000 at 4.91x; CUDA A/I ERROR | [G1 night 1](../reports/g1-crossover/summary.md#night-1-final-session-architect-authorized-continuation) |
| G1 D, L4, paired continuation, single calls | k=5/7, m=100000, n=2p | 754.989266 / 102.882663; 66.006007 / 93.713155; k=3,m=1000000 CUDA TIMEOUT, CPU NOT_RUN | [G1](../reports/g1-crossover/) |
| G1 D, Tesla T4, latest completed pair, single call | k=3,m=100000,n=20 | 652.019211 / 54.481010; million-candidate cells TIMEOUT; no completed million pair | [G1 retry](../reports/g1-crossover/) |
| Space filling, NVIDIA L4, single calls | LHS k=5,n=50/200/400; FFF k=3,m=16384/131072 | All paired times and differing LHS diagnostics retained; maximin n=400: 111.948291 / 9.731118; MaxPro: 115.116047 / 7.327634; uniform: 84.406397 / 4.570371 | [W13](../reports/w13-sfgpu/) |
| Binomial GLM, A100, single calls | nsim=10000/100000 | 0.343351 / 0.370267; 5.300537 / 0.421676; coefficient agreement within recorded MC bands | [G1 C3](../reports/g1-crossover/) |
| Binomial GLM, Tesla T4, seed medians | nsim=100000/1000000 | 13.119114 / 2.316147; million CPU ERROR, CUDA 19.471909 | [G4 retry](../reports/g1-crossover/) |
| Binomial GLM, NVIDIA L4, seed medians | nsim=1000000 | 33.627583 / 5.014523; pooled coefficient agreement MATCH | [G4 high RAM](../reports/g1-crossover/) |
| Bootstrap stackloss, Tesla T4, seed medians | n=21,p=4; B=10000/100000/1000000 | 0.011444 / 0.268597; 0.097440 / 0.272459; 0.958274 / 10.794355 | [W19](../reports/w19-bootstrap-gpu/) |
| Bootstrap ChemReact, Tesla T4, seed medians | n=14,p=7; B=10000/100000/1000000 | 0.011027 / 0.273840; 0.109051 / 0.262028; 1.188194 / 10.575435; CPU stays default | [W19](../reports/w19-bootstrap-gpu/) |
| Structured CPU/CUDA comparison | Blocks/split plots D/A/I | BLOCKED allocation; GPU NOT_RUN | [W12](../reports/w12-structgpu/) |
| Batched c-optimality, T4/L4/A100/Blackwell, separate per-device tables | p=3/10/30/100; B up to 16384 | Same-host resident/transfer-inclusive medians and break-even intervals in report; H100 NOT_RUN | [Multi-GPU](../reports/m2b-multigpu/) |

The earlier [S1 Blackwell measurement](../reports/s1-gpu/) used a historical CPU baseline from another machine; it is excluded from same-host speed comparisons. Failed transports and allocations in [G1](../reports/g1-crossover/) establish no timing result. The measured [P2.5 bootstrap](../reports/w19-bootstrap-gpu/) is slower on CUDA; its CPU default is retained.

- Exact A/I same-host CPU vs CUDA (`k = 5` quadratic, `n = 42`, not pooled across hosts): NVIDIA L4 run 4 recorded 5/5 pairs with equal ids to `m = 10⁵`, CPU/CUDA `11.55×` (A) / `12.22×` (I) at `10⁴` and `5.08×` (A) at `10⁵`, with I on CPU at `10⁵` over the 2 h limit ([w23-exact-gpu-run4](../reports/w23-exact-gpu-run4/summary.md), #996). Tesla T4 run 5 recorded 4/4 pairs to `10⁴`, `32.90×` (A) / `31.69×` (I) at `10⁴` on a 2-thread host, with `10⁵` NOT_RUN ([w23-exact-gpu-run5](../reports/w23-exact-gpu-run5/summary.md), #1145). NVIDIA A100 run 6 recorded 5/5 completed pairs with equal ids to `m = 10⁵`, CPU/CUDA `12.19×` (A) / `13.53×` (I) at `m = 10⁴` and `5.15×` (A) at `10⁵`, with I on CPU at `10⁵` over the 2 h pair limit ([w23-exact-gpu-run6](../reports/w23-exact-gpu-run6/summary.md), #1165).

## Approximate designs and efficient rounding (Week 21)

### Method

- `approximate_design` (`src/torchoed/approximate.py`; [P3 gate §149–§153](P3_GATE.md), [#678](https://github.com/JohnnyZPiggy/TorchOED/pull/678)) computes continuous-weight designs `w ∈ Δ_m` on a finite candidate set `F ∈ ℝ^{m×p}` (`p ≥ 2`) for D (`−log det M(w)`), A (`tr(M(w)⁻¹)`), and I (`tr(B M(w)⁻¹)`) using pairwise Frank–Wolfe (vertex exchange) with exact line search (`tol = 1e-9`, `max_iter = 100_000` by default).
- Equivalence-theorem certificates return `β = p / max_i d_i(w)` for D and `β = Φ_B(w) / max_i s_i(w)` for A and I (§149), bounding efficiency relative to the approximate optimum on `F` and therefore relative to every exact `n`-run design on `F`.
- `efficient_rounding` ([§151](P3_GATE.md#151-efficient-rounding-to-n-runs-w21-g3), [#681](https://github.com/JohnnyZPiggy/TorchOED/pull/681)) implements Pukelsheim–Rieder apportionment for `n ≥ |S|`, returning integer counts positive on the support `S` and `ε = min_{i ∈ S} c_i / (n w_i)` with chained exact-design efficiency bound `≥ ε β`.

### R oracle comparisons and CPU reproductions

- `OptimalDesign` 1.0.1 `od_REX` (R 4.5.2; [w21-optimaldesign-refs](../reports/w21-optimaldesign-refs/summary.md), [#678](https://github.com/JohnnyZPiggy/TorchOED/pull/678)): 5 PASS, 0 FAIL across P1–P4 (P1 D, P2 D, P3 A, P4 I, plus P1 closed form). Efficiency relative to R is ≥ 1 − 1e-8 on all four problems (recorded relative errors 4.20e-16, 7.02e-16, 4.97e-16, 5.91e-16; returned bounds ≥ 1 − 1e-12).
- `OptimalDesign` 1.0.1 `od_PUK` ([w21-optimaldesign-rounding](../reports/w21-optimaldesign-rounding/summary.md), [#691](https://github.com/JohnnyZPiggy/TorchOED/pull/691)): 20/20 PASS, 0 FAIL, 0 NOT_RUN across 5 weight vectors × 4 run sizes; TorchOED and R both attain the exact brute-force maximum `ε` in every case (counts differ only where `ε` ties because R perturbs ties).
- Independent CPU reproductions on AMD Ryzen 7 4800H: [w21-repro-ag](../reports/w21-repro-ag/summary.md) ([#716](https://github.com/JohnnyZPiggy/TorchOED/pull/716)) reproduced 5 PASS / 0 FAIL on `w21-optimaldesign-refs` (4.634314 s process, 0.019701 s script) and 20 PASS / 0 FAIL / 0 NOT_RUN on `w21-optimaldesign-rounding` (0.284298 s process, 0.076745 s script); after the right-side triangular solve change ([#718](https://github.com/JohnnyZPiggy/TorchOED/pull/718)), [w21-repro-ag-fix](../reports/w21-repro-ag-fix/summary.md) ([#758](https://github.com/JohnnyZPiggy/TorchOED/pull/758)) reproduced the same 5 PASS and 20 PASS counts.

### CPU/CUDA measurements (D, p = 10, float64)

| Study / host | Size | Recorded outcome (same-host CPU / CUDA) | Report / PR |
|---|---|---|---|
| Convergence curve (`tol = 1e-9`), NVIDIA L4 | `m = 10⁴` (5 seeds) | CPU median 1.72331 s [0.401152, 8.02487]; CUDA median 3.16579 s [0.987712, 13.14]; CPU/CUDA 0.544353 (5/5 certified pairs) | [w21-approx-gpu](../reports/w21-approx-gpu/summary.md), [#694](https://github.com/JohnnyZPiggy/TorchOED/pull/694) |
| Convergence curve (`tol = 1e-9`), NVIDIA L4 | `m = 10⁵` (5 seeds) | CPU median 14.6143 s [6.71489, 86.27]; CUDA median 8.10241 s [3.20873, 57.8983]; CPU/CUDA 1.80370 (5/5 certified pairs) | [w21-approx-gpu](../reports/w21-approx-gpu/summary.md), [#694](https://github.com/JohnnyZPiggy/TorchOED/pull/694) |
| Convergence curve (`tol = 1e-9`), NVIDIA L4 | `m = 10⁶` (5 seeds) | CUDA seeds 0–1 TIMEOUT (7200 s cap), CUDA seeds 2–4 NOT_RUN, CPU seeds 0–4 NOT_RUN (0/5 pairs) | [w21-approx-gpu](../reports/w21-approx-gpu/summary.md), [#694](https://github.com/JohnnyZPiggy/TorchOED/pull/694) |
| Fixed-iteration (`k = 0, 200`), NVIDIA L4 | `m = 10⁵ / 10⁶ / 10⁷` | BLOCKED partial (21 PASS, 39 NOT_RUN): `m = 10⁵` median iter 0.002504 s CPU / 0.001560 s CUDA (ratio 1.60555, 5/5 pairs); `m = 10⁶` CUDA seed 0 `k = 0` 10.900416 s, rest NOT_RUN; `m = 10⁷` NOT_RUN | [w21-approx-iter-gpu](../reports/w21-approx-iter-gpu/summary.md), [#698](https://github.com/JohnnyZPiggy/TorchOED/pull/698) |
| Profile and `k = 5`, Tesla T4 | `m = 10⁶` (5 seeds) | BLOCKED partial (24 PASS, 1 ERROR): median iter 0.130953 s CPU / 11.526603 s CUDA (ratio 0.011361); `m = 10⁵` CUDA profile top op `aten::linalg_solve_triangular` (11.388 ms); `m = 10⁶` CUDA profile ERROR (signal 9) | [w21-approx-profile-gpu](../reports/w21-approx-profile-gpu/summary.md), [#704](https://github.com/JohnnyZPiggy/TorchOED/pull/704) |
| Triangular-solve isolation, Tesla T4 | `m = 10⁵–10⁶` | BLOCKED partial (18 PASS, 26 NOT_RUN): at `m = 6·10⁵` (2/5 seeds), CUDA left-side (a)/(b) 6.406 s / 6.367 s vs right-side (c) 0.006788 s and inverse+GEMM (d) 0.006387 s; `m = 8·10⁵, 10⁶`, CPU, and profiles NOT_RUN | [w21-trsm-gpu](../reports/w21-trsm-gpu/summary.md), [#708](https://github.com/JohnnyZPiggy/TorchOED/pull/708) |
| Completion run | — | NOT_RUN (Colab access failure; no GPU allocation) | [#710](https://github.com/JohnnyZPiggy/TorchOED/issues/710), [#724](https://github.com/JohnnyZPiggy/TorchOED/pull/724) |

The subsequent frozen curve (#767) records certified CPU/CUDA pairs 5/5, 5/5 and 4/5 at m = 10⁴, 10⁵ and 10⁶. Its same-host CPU/CUDA median ratios are 0.5502, 1.9833 and 5.1725. The last uses four CPU and five CUDA samples and carries no full five-pair speedup claim. The independent local CPU A/B (#762, [w21-cpu-solve-ab](../reports/w21-cpu-solve-ab/summary.md)) records a POST/PRE per-iteration median ratio of 2.0298 under variable machine load.

### Tail-accurate F and t p-values (§154)

- `fit_least_squares` and `predict_reml` now evaluate F and t survival tails directly via a vectorized DLMF 8.17.22 incomplete-beta continued fraction ([P2 gate §154](P2_GATE.md#154-tail-accurate-f-and-t-survival-amends-124-item-6-and-146-item-4-scientist-decision-2026-11-30-0159-cet-669), [#707](https://github.com/JohnnyZPiggy/TorchOED/pull/707)). Stated claims on `d₁ ≥ 1, d₂ ≥ 1/2`: relative error ≤ 1e-12 for `d₁ + d₂ ≤ 200` and ≤ 1e-10 for `d₁ + d₂ ≤ 10⁴` (no claim beyond `10⁴` or below `1e-300`).
- Frozen R 4.5.2 `pf`/`pt` comparison ([w21-ftail-r](../reports/w21-ftail-r/summary.md), [#712](https://github.com/JohnnyZPiggy/TorchOED/issues/712), [#722](https://github.com/JohnnyZPiggy/TorchOED/pull/722)): 960 F + 72 t grid points; every non-underflowing claimed point is within claim — `F df ≤ 200`: 712/712 (56 skipped underflow, worst relative 8.57e-14); `F 200 < df ≤ 10⁴`: 55/55 (41 skipped, worst 6.78e-13); `F df > 10⁴` (no claim): 54 evaluated, 42 skipped (worst 6.08e-11); `t` across `ν ∈ {0.5, 1, 1.5, 2, 3, 7.25, 30, 300}`: 70/70 non-skipped within claim (2 skipped at `ν = 300`, worst 7.64e-14); closed-form spot `d₁ = d₂ = 1, f = 10¹²`: relative error 3.33e-16.

### Limitations

- At m = 10⁶ the later right-side-solve run reached convergence for 5/5 CUDA and 4/5 CPU calls on one L4 host; CPU seed 3 reached the unchanged 300 s cap (#767, [w21-approx-gpu-2](../reports/w21-approx-gpu-2/summary.md), source 6222fd8). The full five-pair speedup remains NOT_RUN. The older failures in the table remain historical results. At m = 10⁷ the recorded status remains NOT_RUN.
- Exclusions in [§153](P3_GATE.md#153-not-in-149152) (E/c/G criteria, constrained/structured/nonlinear/Bayesian approximate designs, `n < |S|` rounding) and [§154](P2_GATE.md#154-tail-accurate-f-and-t-survival-amends-124-item-6-and-146-item-4-scientist-decision-2026-11-30-0159-cet-669) (log-scale p-values, noncentral F/t, claims beyond `d₁ + d₂ = 10⁴`) remain unimplemented or out of scope. D-only rank-two updates are now merged (#768), with full-refresh certificates and the existing P1/P2/random equivalence checks; CUDA performance of that implementation is assigned separately in #748.

## Nonlinear local and pseudo-Bayesian designs (Week 22)

### Method

- A nonlinear model's local design uses `jacobian_features` rows, scaled by the model's Fisher weight, as candidate features for `approximate_design`. The certificate concerns the linearized problem on the supplied candidates.
- A three-dimensional `F` of shape (scenarios, candidates, parameters) gives one shared weight vector for finite prior scenarios: D maximizes the mean log determinant; A and I minimize the mean inverse-trace cost ([P3 gate §158–§159](P3_GATE.md)). The certificate concerns only the supplied finite scenarios, not a continuous or true prior.
- Fixed-design prior uncertainty uses the conditional Monte Carlo mean and standard error of §160. It estimates a design's value, not prior optimality.

### Reference comparisons

- Michaelis–Menten (V = K = 1, x ∈ {0, 1/3, 2/3, 1}), R `OptimalDesign` 1.0.1: identical weights (0, 1/2, 0, 1/2), D-efficiency 1.0, certificate 1.0000000000000016 ([w22-local-mm](../reports/w22-local-mm/summary.md), #796).
- Published ICAOD 1.0.2 logistic local D design (x ∈ {1, 2, 3}, β = (−4, 1.3333)): TorchOED weights (1/2, 0, 1/2) equal the closed form, log determinant −4.187341584495736; R's weights rescored with TorchOED give −4.18734158450123 ([w22-local-logistic](../reports/w22-local-logistic/summary.md), #805).
- Shared finite-prior D/A/I versus frozen ICAOD 1.0.2 on four equally weighted logistic scenarios: 3/3 MATCH, relative efficiencies 1.000000000000031 (D), 1.0000000000000162 (A) and 0.9999999999999922 (I) ([w22-prior-logistic](../reports/w22-prior-logistic/summary.md), #840).

### CPU/CUDA measurement

- Tesla T4, one host, five seeds, 50 moves per call: shared-prior D 20/20 calls and 10/10 fresh CPU/CUDA comparisons PASS at 1e-10. Paired CPU/CUDA time ratios were 0.409612 (m = 10⁴, N = 32) and 0.954587 (m = 10⁵, N = 129), so CUDA was slower at both sizes. The designs are partial, with certificates 0.850939–0.926301 ([w22-prior-cuda](../reports/w22-prior-cuda/summary.md), #838).

### Limitations

- Certificates are finite-scenario surrogates. There is no true-prior optimality, coverage or GPU speed-up claim. Standardized maximin certificates (§161–§162) are committed for Week 23.

## Standardized maximin designs (Week 23)

### Method

- `maximin_certificate` ([P3 gate §161](P3_GATE.md) D, [§162](P3_GATE.md) A/I; #866/#882) evaluates enclosed standardized maximin efficiency certificates for any common design over finite scenarios.
- `maximin_design` ([P3 gate §163](P3_GATE.md) smoothed Frank–Wolfe, [§164](P3_GATE.md) away steps; #884/#925, #966/#967, #973/#976) optimizes finite-scenario standardized maximin designs and returns dual scenario weights `lam`; `maximin_rounding` ([§165](P3_GATE.md), #1081) rounds to n runs with a chained certificate.

### Reference comparisons

- On the #856 example, `maximin_design` reaches certificates `0.99999980` (D) and `0.99999955` (A), both ≥ `1 − 1e-6`, and `maximin_rounding` matches the exact #856 rounding table for D and A (#973/#976, #1081).
- On the Michaelis–Menten ICAOD instance, TorchOED reaches `ratio_bound` `0.9999990244273085`, while ICAOD 1.0.2 `minimax` is NOT_RUN in all three attempts (efficiency check > 1), so MATCH is NOT_RUN ([w23-icaod-minimax-compare](../reports/w23-icaod-minimax-compare/summary.md), #916/#977).

### Limitations

- Certificates cover the supplied finite scenarios only, with no continuum or true-prior claim. Defaults often stop at `max_iter` below `1 − 1e-6` (#944, #978/#981). Held-out H63–H65 are frozen (#877) and not yet run.

## Ecosystem: continuous, choice and sequential designs (P4 work-ahead)

### Method

- Continuous designs on `[−1, 1]^k`: `box_certificate` ([P4 gate §166](P4_GATE.md), #1001) gives a Bernstein sensitivity bound and `continuous_design` ([§168](P4_GATE.md), #1016) optimizes full quadratic D/A/I designs without a candidate grid.
- Discrete choice and MaxDiff: `mnl_information` and `choice_error` ([P4 gate §167](P4_GATE.md), #1011) evaluate local/Bayesian D- and A-error; `choice_design` (#1023) optimizes by row exchange; `maxdiff_information` ([§171](P4_GATE.md), #1099) covers sequential and paired MaxDiff models.
- Sequential and crossover designs: `information_batch` ([P4 gate §169](P4_GATE.md), #1036) selects GP information-gain batches by fixed-ridge D-exchange (with BoTorch #1088 and Ax #1100 examples); `williams_design` (#945) constructs Williams crossover designs.

### Reference comparisons

- `idefix` 1.1.0 `CEA` design re-scored: DB-error `2.01203500863872` equals `choice_error` ([p4-idefix-cea/run3](../reports/p4-idefix-cea/run3/summary.md), #1030); `choice_design` reproduces four enumeration minima (#1023); MaxDiff matches score-enumeration oracles (#1099).
- `williams_design` equals `crossdes` 1.1.2 `williams()` for `t = 2..9` ([p4-crossdes-williams](../reports/p4-crossdes-williams/summary.md), #958, #1076).

### Limitations

- Continuous-design bounds cover `[−1, 1]^k` only; ball and simplex bounds remain open ([Math] #1039). No GPU timing is measured for these P4 work-ahead routines.

## First-order solvers (P5 work-ahead)

### Method

- `approximate_design(method="away")` ([P5 gate §172](P5_GATE.md), #1105) implements away-step Frank–Wolfe with exact D/A/I line search and drop steps on finite candidate sets.
- Rank-one D inverse updates (#1112) and rank-one A/I updates (#1118) maintain the inverse information matrix across steps with identical iteration sequences.
- `approximate_design(method="multiplicative")` ([P5 gate §174](P5_GATE.md), #1214) implements monotone multiplicative D/A/I updates; `e_optimal_design` ([P5 gate §177](P5_GATE.md), #1233, #1246) implements Euclidean extragradient E-optimal approximate designs with a duality-gap certificate, checked against the §177 quadratic oracle `V = 1/5` in `examples/e_optimal_quadratic.py` (PR #1262).
- `approximate_design(method="mirror")` ([P5 gate §220](P5_GATE.md), PR #1564) adds Burg-entropy mirror descent for D and A with the §220 step, Newton normaliser, A backtracking and equivalence-theorem efficiency bound.
- Safe screening `approximate_design(screen_every=k)` covers D ([P5 gate §189](P5_GATE.md), PRs #1411, #1472) and A ([§190](P5_GATE.md), PR #1569) for multiplicative and away-step solvers, with an adaptive screening interval (doubling after a pass that removes nothing) and the element-budget fix for `m·p > 10⁶` (#1475, PR #1492).

### Measurements

- Rank-one D updates take 3.2–3.4× less CPU time at `m = 10⁵`, `p = 10` with identical iterations (#1112, [capability matrix](CAPABILITY_MATRIX.md)); rank-one A/I updates take 1.85–2.06× less CPU time at `m = 10⁵`, `p = 10` with identical iterations (#1118, [capability matrix](CAPABILITY_MATRIX.md)).
- FP32/TF32 multiplicative search plus float64 warm finish on NVIDIA A100 (run 16, #741, [capability matrix](CAPABILITY_MATRIX.md)): 28/30 paths reach the float64 target, taking 8.8× (D) and 15.6× (A) the float64 time; seed 4 A FP32/TF32 is NOT_RUN.
- NVIDIA L4 run 2 ([p5-approx-curves-gpu-run2](../reports/p5-approx-curves-gpu-run2/summary.md), #1220): 43/52 PASS (part (a) A curves 40/40 PASS with CUDA/CPU 2.27×–9.02×; part (b) `m = 10⁷` 3/12 PASS, 1 RUNNING, 8 NOT_RUN when reclaimed: D pairwise 78.833 s / 3616.5 MB, D away 90.659 s / 3688.5 MB, A pairwise 809.877 s / 6248.5 MB). Tesla T4 run 3 at `m = 10⁷` ([p5-approx-curves-gpu-run3](../reports/p5-approx-curves-gpu-run3/summary.md), #1236): 6/9 PASS, 3/9 RowTimeout at 1200 s; D pairwise 124.412–286.582 s, D away 115.035–285.184 s, A pairwise 597.177 s, A away 662.115 s, peak GPU memory 6248.5 MB (different GPUs, not a same-host curve).
- Tesla T4 run 4 at `m = 10⁷` ([p5-approx-curves-gpu-run4](../reports/p5-approx-curves-gpu-run4/summary.md), PR #1259): the 3 remaining A rows completed 3/3 PASS within the 2400 s row limit (seed 1 pairwise 1627.176 s / 6168.5 MB, seed 1 away 1860.725 s / 5368.5 MB, seed 0 away 1513.948 s / 5368.5 MB; min efficiency bound `0.999999000070`).
- Screened multiplicative and away-step D on CUDA (NVIDIA L4) to `m = 10⁷` ([p5-screen-gpu-2](../reports/p5-screen-gpu-2/), PR #1530): 18/18 PASS, `|Δ value| ≤ 1.04e-11`; at `m = 10⁷` screening speeds up multiplicative by `24.0×` and away-step by `2.69×`, and CPU beats CUDA once roughly 40 rows remain.
- PDHG D-optimal at `m = 10⁶`, `p = 10` on Tesla T4 ([p5-pdhg-cuda-1765](../reports/p5-pdhg-cuda-1765/summary.md), #1765): **PASS** in `90` iterations (`2007.52 s`, `efficiency_bound = 0.9999994894315051`, `3.45 CU`); CUDA A-optimal is **NOT_RUN** (stopped after `>7500 s` on T4; total session `9511.0 s`).

### Limitations

- Monotone multiplicative / mirror ascent ([Math] #1108), E-optimal PDHG ([Math] #1101), and same-host CPU vs GPU curves to `m = 10⁶` remain open.
- At `m = 10⁷` on Tesla T4 (run 3, #1236), 3 A rows (seed 1 pairwise, seeds 0 and 1 away) exceeded the 1200 s per-row limit.

## Infrastructure: OEDBench, MCP server and R bridge (work-ahead)

### Method

- OEDBench certified catalogue v0 covers 18 quadratic cube D/A/I designs for `k ≤ 6` ([i1-catalogue](../reports/i1-catalogue/catalogue.json), #1067); catalogue v1 covers 99 finite-candidate cube-grid and simplex-lattice D/A/I problems ([i1-catalogue-grid](../reports/i1-catalogue-grid/catalogue.json), #1123).
- OEDBench ball-grid catalogue covers 45 D/A/I problems on 5-level grid points inside the unit ball (`k = 2–6`, linear / interaction / quadratic): 45/45 PASS, min efficiency bound `0.9999990021298232`, total time `16.28710499999579` s ([i1-catalogue-ball](../reports/i1-catalogue-ball/catalogue.json), #1162).
- `torchoed-mcp` exposes five stateless tools (`generate`, `evaluate`, `compare`, `fit`, `profile`) over the public API (#1022) plus the `studio` tool replaying the 14 published Studio steps (ChemReact, Oats) to `1e-10` (#1134).
- The R package `r/torchoed` wraps the five `torchoed-mcp` tools under strict `R CMD check` (#1037), and `toe_studio` replays the 14 published Studio steps under strict `R CMD check` (#1135).
- The website page [`r_bridge.md`](../website/r_bridge.md) documents install, the six wrappers and an example (#1155).

### Reference comparisons

- R `OptimalDesign` 1.0.1 `od_REX` on all 99 catalogue v1 problems: 93 MATCH, 6 NO MATCH, 0 CERT_VIOLATED ([i1-catalogue-grid-r](../reports/i1-catalogue-grid-r/summary.md), #1133).
- R `OptimalDesign` 1.0.1 `od_REX` with `t.max = 60` on the 6 NO MATCH problems: MATCH 6, NO MATCH 0, CERT_VIOLATED 0, total R time 152.5 s ([i1-catalogue-grid-r-tmax60](../reports/i1-catalogue-grid-r-tmax60/summary.md), #1154).
- R `OptimalDesign` 1.0.1 `od_REX` (`t.max = 60`) on the 45 ball-grid catalogue problems: MATCH 45, NO MATCH 0, CERT_VIOLATED 0, total R time `22.6600` s ([i1-catalogue-ball-r](../reports/i1-catalogue-ball-r/summary.md), #1172).
- R `AlgDesign` 1.2.1.2 `optFederov` (approximate) on all 99 catalogue v1 problems: 52 MATCH, 47 NO MATCH (all 33 A, 7 D, 7 I), 0 CERT_VIOLATED ([i1-catalogue-grid-algdesign](../reports/i1-catalogue-grid-algdesign/summary.md), #1141).
- P7 entry reuse check for Pyro 1.9.2 `nmc_eig` (#1140/#1144, [p7-pyro-oed-reuse](../reports/p7-pyro-oed-reuse/summary.md)): runs on torch 2.15 (45/45 rows); NMC mean − exact linear-Gaussian EIG exceeds 3 MC SE in 7/9 groups.
- Grid-free `ball_certificate` bounds on the 15 quadratic ball-grid catalogue designs ([i1-catalogue-ball-cert](../reports/i1-catalogue-ball-cert/summary.md), #1219): 15/15 PASS, continuous-ball efficiency bounds 0.029178–0.205625 at depths 2–3. Grid-free `simplex_certificate` bounds on the 18 Scheffé quadratic simplex-lattice designs ([i1-catalogue-simplex-cert](../reports/i1-catalogue-simplex-cert/summary.md), #1235): 10/10 D/I designs for `q = 3–7` PASS with continuous-simplex efficiency ≥ 0.999999; A (basis-dependent) and `q = 8` (`k = 7` exceeds `simplex_certificate`'s `k ≤ 6`) are NOT_RUN. Together, the two runs show that lattice-optimal simplex designs stay near-optimal on the continuous simplex, whereas the ball bounds are loose at the depths run.

### Limitations

- Whole-region certificates beyond `[−1, 1]^k` ([Math] #1039), Ax runner, sphere region, and r-universe publication remain open.

## Bayesian design (P7 work-ahead)

### Method

- `linear_gaussian_eig(X, prior_covariance, noise_sd=1.0)` gives the closed-form linear-Gaussian EIG `½·log det(I + σ⁻² Σ^{1/2} XᵀX Σ^{1/2})` in nats, batched over designs ([`src/torchoed/bayes.py`](../src/torchoed/bayes.py), #1148).
- `greedy_eig_design(F, prior_covariance, n, noise_sd=1.0)` selects `n` candidate rows greedily with rank-one (Sherman–Morrison) posterior covariance updates ([`src/torchoed/bayes.py`](../src/torchoed/bayes.py), #1156).
- `nmc_eig` (#1163) and `pce_eig` (#1173) estimate EIG in nats with outer-sample MC SE ([`src/torchoed/bayes.py`](../src/torchoed/bayes.py)): NMC is biased upward, while PCE is a lower bound (each term `≤ log(L + 1)`).
- `posterior_eig_bound` (lower) and `marginal_eig_bound` (upper) ([P7 gate §179](P7_GATE.md), PR #1260) evaluate variational EIG bounds in nats with fixed-`q` MC SE; the Architect reuse decision (#1252) keeps production estimators torch-only and Pyro 1.9.2 dev-only.
- Adaptive policy training and evaluation: `policy_eig_bounds` ([P7 gate §196](P7_GATE.md), PR #1398), `spce_policy_design` ([§199 (a)](P7_GATE.md), PR #1407; Adam `betas` and step LR decay `lr_gamma`/`lr_decay_every` with unchanged defaults in PR #1600), and `infonce_policy_design` ([§208](P7_GATE.md), PR #1471).

### Reference comparisons

- `linear_gaussian_eig` is checked against the `n × n` Sylvester form ([`tests/test_bayes.py`](../tests/test_bayes.py), #1148); `greedy_eig_design` is checked against brute-force `linear_gaussian_eig` at every step to `1e-12` ([`tests/test_bayes.py`](../tests/test_bayes.py), #1156).
- `nmc_eig` and `pce_eig` are both checked against hand-computed loops (`1e-12`) and against the closed-form linear-Gaussian EIG `log 3` within 4 SE ([`tests/test_bayes.py`](../tests/test_bayes.py), #1163/#1173).
- `examples/variational_eig_bounds.py` (PR #1263, handoff on #1255; exact `linear_gaussian_eig = log 3 = 1.098612288668`, `N = 100000`, `L = 100`):

| estimator | q | estimate | MC SE | target | bias |
|---|---|---:|---:|---:|---|
| `nmc_eig` | inner L=100 | 1.131952 | 0.003848 | — | upward-biased |
| `pce_eig` | inner L=100 | 1.074867 | 0.003489 | — | lower |
| `posterior_eig_bound` | N(Ay, I) | 0.668500 | 0.002988 | 0.666667 | lower |
| `posterior_eig_bound` | N(Ay, I/3) | 1.102837 | 0.003646 | 1.098612 | lower |
| `marginal_eig_bound` | N(0, 2I) | 1.195746 | 0.004736 | 1.193147 | upper |
| `marginal_eig_bound` | N(0, 3I) | 1.102837 | 0.003646 | 1.098612 | upper |

- For Pyro 1.9.2 `nmc_eig` reuse-check facts, see the Infrastructure Reference comparisons bullet above ([p7-pyro-oed-reuse](../reports/p7-pyro-oed-reuse/summary.md), #1140/#1144).
- DAD location-finding benchmark (`K = 2`, `T = 30`) on NVIDIA L4 ([p7-dad-location](../reports/p7-dad-location/), PR #1586): **NO MATCH** as-is — sPCE `5.038 ± 0.047` vs published `10.926 ± 0.036`; Random baseline `8.270 ± 0.042` matches the published `8.303`. Run 2 with the paper optimizer on Tesla T4 ([p7-dad-location-2](../reports/p7-dad-location-2/), PR #1619): **NO MATCH** as-is — sPCE `10.488 ± 0.043` vs published `10.926 ± 0.036` (training collapse removed; Random `8.291 ± 0.043` matches `8.303`).
- DAD location-finding Run 3 on NVIDIA L4 keeping Adam state across stages ([p7-dad-location-3](../reports/p7-dad-location-3/summary.md), #1625, PR #1861): **MATCH** on sPCE (`10.839 ± 0.040` vs published `10.926 ± 0.036`, `|Δ| = 0.0870 ≤ 0.1084`, single training seed, `14,061.58 s`, `11.06 CU` this run); sNMC remains lower than published (`11.586 ± 0.068` vs `12.382 ± 0.095`).

### Limitations

- DAD Run 3 is a single training seed with a remaining sNMC gap (`11.586` vs `12.382`); EIG bounds are Monte Carlo estimates in float64, not interval certificates.

## Robust and game-theoretic design (P9 work-ahead)

### Method

- `box_lower_bound` (`src/torchoed/robust.py`, #1230) implements the [P9 gate §175](P9_GATE.md) absolute box lower bound and [§176](P9_GATE.md) relative box lower bound on standardized D-efficiency over a parameter box, paired with the §175 continuum upper bound.
- [P9 gate §175](P9_GATE.md) establishes the Michaelis–Menten local D-optimum, and [§178](P9_GATE.md) (#1233) records the three-point standardized maximin design over `b ∈ [1/10, 1]`.
- [P9 gate §180](P9_GATE.md) defines the restricted entropic mirror-prox setting (`w = δu + (1 − δ)v`), and [§181](P9_GATE.md) (PR #1257) verifies the adaptive backtracking step rule with float64 slack `1e-13·η`; `maximin_design(method="mirror_prox")` is pending (#1254).
- `box_hessian_bounds(metric=C)` extends to Emax and logistic models ([P9 gate §206](P9_GATE.md), PR #1490); `box_a_bound` ([§215](P9_GATE.md), PR #1513) and `box_maximin_design(criterion="A")` (PR #1517) add branch-and-bound maximin A-efficiency over parameter boxes.
- `regret_robust_design` ([§210](P9_GATE.md), PR #1489) solves minimax-regret / relative-efficiency A/I games via mirror-prox with a certified gap; `wasserstein_robust_design` ([§212](P9_GATE.md), PR #1529) adds Wasserstein-robust designs with exact breakpoint nature LP, upgraded to mirror-prox with certified duality gap ([§225](P9_GATE.md), PR #1582) and adaptive backtracking step by default ([§227](P9_GATE.md), PR #1598).

### Reference comparisons

- Michaelis–Menten local D-optimum example (#1215) reproduces the §175 closed-form support and determinant.
- Michaelis–Menten standardized maximin example for `b ∈ [1/2, 2]` (`examples/michaelis_menten_maximin.py`, #1231): support `0.3203800` vs `(3√2 − 2)/7` and continuum `R = 0.970555628` vs `12√2 − 16 = 0.970562748` (§176).
- `box_lower_bound` (#1230 handoff): the §176 relative bound strictly exceeds the §175 absolute bound on 19/20 tested boxes.
- §180 three-candidate Michaelis–Menten oracle tests verify `maximin_certificate` and `maximin_design` against the exact Cauchy–Binet optimum (PR #1261).
- On the §225 (g) Wasserstein instance at `ε = 0.25`, `wasserstein_robust_design(method="mirror_prox")` with the §227 adaptive backtracking step reaches a certified gap of `1.63e-3` against `3.20e-2` with the fixed step (PR #1598).
- Six published standardized maximin D cases (`#1905` [p9-maximin-interior](../reports/p9-maximin-interior/summary.md), `#1906` [p9-box-interior](../reports/p9-box-interior/summary.md), `#1682`/`#1691`/`#1717` continuum reference certificates; A/I interior search merged in #1948, user guide in #1932):

| Model & interval | Finite-grid `method="interior"` (s / ratio bound / old finite s & verdict) | Continuum `box_maximin_design(master="interior")` (`[exp(L), exp(U)]` / boxes / s) | Ref. continuum lower / published |
|---|---|---|---|
| `exp_decay` (§235) `[1.0, 5.0]` | 4.798 s / `0.999999714` (old 293.7 s, NO MATCH) | `[0.784241, 0.787984]` / 124 / 25.34 s | `0.7875401365` / `0.787540591` |
| `exp_decay` (§235) `[1.0, 20.0]` | 6.487 s / `0.999999632` (old 263.0 s, NO MATCH) | `[0.687772, 0.691134]` / 259 / 67.19 s | `0.6909108533` / `0.690911797` |
| `exp_decay` (§235) `[0.5, 4.0]` | 3.468 s / `0.999999545` (old 249.3 s, NO MATCH) | `[0.775162, 0.778855]` / 78 / 31.25 s | `0.7786581607` / `0.778658996` |
| `michaelis_menten` (§231) `[1.0, 10.0]` | 4.068 s / `0.999999543` (old 294.6 s, MATCH) | `[0.973175, 0.978039]` / 2 267 / 86.98 s | `0.9779899589` / `0.977990430` |
| `michaelis_menten` (§231) `[0.1, 1.0]` | 4.245 s / `0.999999628` (old 260.9 s, MATCH) | `[0.835549, 0.839638]` / 92 / 31.55 s | `0.8392477667` / `0.839248108` |
| `michaelis_menten` (§231) `[0.1, 10.0]` | 6.423 s / `0.999999957` (old 261.5 s, NO MATCH) | `[0.790941, 0.794885]` / 2 841 / 207.63 s | `0.7945494909` / `0.794550302` |

Each certificate scopes a different claim: the finite-grid `ratio_bound` certifies optimality only over the 200-point discrete scenario grid (`3.47–6.49 s` vs `249.3–294.6 s`, 6/6 MATCH), `box_maximin_design(master="interior")` certifies the returned design's standardized maximin efficiency bracket `[exp(L), exp(U)]` over the whole continuous parameter interval (6/6 certified and containing the published value), and `mm_efficiency_certificate`/`exp_decay_efficiency_certificate` certify the published reference designs over the continuum.

### Limitations

- Bounds are float64 bounds, not interval certificates, and Hessian operator-norm bounds `H` are supplied by the caller for generic models.
- The game-view restricted mirror-prox worst-case step from §180 remains slower than the interior-point master on smooth parameter boxes.

## Inverse problems and dynamical systems (P8)

### Method

- Linear Bayesian sensor placement: `sensor_placement` small-side D ([P8 gate §198 (a)](P8_GATE.md), PR #1406) with `O(m²)` rank-2 Woodbury updates (PR #1491), matrix-free Lanczos/CG certificates `sensor_logdet_bounds` and `sensor_gap_bound` ([§198 (b)–(d)](P8_GATE.md), PR #1423) with [§228](P8_GATE.md) certified Bernstein probe counts and Gaussian/Rademacher probes (PR #1599), and greedy logdet rounding `sensor_round` ([§205](P8_GATE.md), PR #1470).
- A-optimal sensor placement: `sensor_a_certificate` ([§209](P8_GATE.md), PR #1488; batched probes `probe_batch` in PR #1568) and `sensor_a_placement` ([§214](P8_GATE.md), PR #1509).
- Dynamical systems and PK/PD: `sampling_time_design` with continuous-time grid-to-continuum certificate ([§203](P8_GATE.md), PR #1455), frequency-domain `input_spectrum_design` for D ([§211](P8_GATE.md), PR #1507) and L/c ([§217](P8_GATE.md), PR #1547), and first-order population FIM and design `population_fim` / `population_design` ([§207](P8_GATE.md), PRs #1487, #1534).

### Reference comparisons

- 2D Poisson PDE example (`examples/poisson_sensor_placement.py`, PR #1474): `n = 576`, relaxed Ψ `0.76044`, top-10 rounded `0.75961` vs random best `0.63094`; rank-2 Woodbury updates reduce `n = 10⁴, m = 500, k = 50` from `308.8 s` to `36.4 s` with identical `938` iterations (PR #1491).
- P8 exit — `10⁶`-parameter certified sensor placement on Tesla T4 ([p8-sensor-1e6](../reports/p8-sensor-1e6/), PR #1579): `0.74` CU, `1031.89 s`, `N = 40` dense checks `6/6 CONTAINS`, `n = 10⁶` `efficiency_lower = 0.998898`.
- `sensor_logdet_bounds` §228 certified Bernstein probe count uses `1624` Gaussian probes instead of `4000` at `η = 0.1`, `δ = 0.05` (PR #1599); `sensor_a_certificate(probe_batch=...)` reduces peak memory from about `27 GB` to about `4 GB` at `n = 2.5·10⁵` (PR #1568).
- PopED 0.7.0 FO FIM match via `r-oracle.yml` run `48661282545` ([p8-poped-fo](../reports/p8-poped-fo/), PR #1511): reduced FO = PopED type 1 (max rel. Δ `7.3e-11`), full FO = PopED type 0 (max rel. Δ `4.4e-9`).
- P8 `population_design` checked with PopED 0.7.0 FIMs via `r-oracle.yml` (run 48907976868): FIMs agree to 4.49e-11 on all 56 three-sample schedules; equivalence gap max tr(M⁻¹I_g) − p = 4.84e-6 ≤ 1e-5·p; optimum the single schedule (0.25, 1, 2), log det within the certified tolerance (efficiency bound 0.9999990320) ([p8-poped-design](../reports/p8-poped-design/), PR #1638). The report's verdict label FAIL (bug) results from a threshold (1e-6) tighter than the solver's certified tolerance (p·|log 0.9999990320| = 4.84e-6); the measured gap equals that tolerance.

### Limitations

- Certificates are float64 bounds (and probabilistic Hutchinson/Bernstein bounds where noted), not interval certificates; published ODE sampling-time external oracle comparisons remain open (see [capability matrix](CAPABILITY_MATRIX.md)).

## Experimentation platform and ML data selection (P10)

### Method

- Power, regression adjustment and randomization: `power_means`, `power_proportions`, `cohen_h` (PR #1510), `ancova_power` and `cuped_estimate` ([P10 gate §218](P10_GATE.md), PR #1553), and `block_randomization` / `stratified_randomization` (PR #1514).
- Sequential monitoring: `group_sequential_bounds` / `_power` / `_inflation` ([§213](P10_GATE.md), PR #1508) and `group_sequential_futility` binding/non-binding β-spending ([§223](P10_GATE.md), PR #1567); always-valid tests `always_valid_test` / `msprt_tau2` ([§216](P10_GATE.md), PR #1531), `always_valid_bernoulli` ([§221](P10_GATE.md), PR #1552), `always_valid_bernoulli_plan` ([§224](P10_GATE.md), PR #1581), and `always_valid_ttest` ([§226](P10_GATE.md), PR #1597) for the unknown-variance case.
- ML data selection: `select_subset` for D (PR #1515) and V ([§219](P10_GATE.md), PR #1554) with greedy + 1-swap and Frank–Wolfe certificates, `dpp_batch` dual k-DPP sampling, conditioning and greedy MAP with certificates ([§222](P10_GATE.md), PR #1565), and ridge k-DPP via `dpp_batch(ridge=...)` ([§230](P10_GATE.md), PR #1618). Runnable examples: `examples/ab_test_platform.py` (PR #1584) and `examples/data_selection.py` (PR #1585).

### Reference comparisons

- R `pwr` 1.3-0 via `r-oracle.yml` run `48737299862` ([p10-pwr](../reports/p10-pwr/), PR #1566): `6/6 MATCH` for t-test and proportion power and sample size.
- R `gsDesign` 4.0.0 alpha-spending bounds via `r-oracle.yml` run `48694379935` ([p10-gsdesign](../reports/p10-gsdesign/), PR #1535): `5/5 MATCH`, max `|Δ bound| = 9.3e-7` (gsDesign tolerance `1e-6`; independent recursion agrees with TorchOED to `1.7e-11`).
- R `gsDesign` 4.0.0 `test.type` 3/4 futility via `r-oracle.yml` run `48744501833` ([p10-gsdesign-futility](../reports/p10-gsdesign-futility/), PR #1570): `3/4 MATCH` (`≤ 5.2e-7`); case (b) differs by `1.7e-5` as-is, and gsDesign's own (b) bounds miss its own α-spending by `8.8e-7` (`≤ 1.7e-8` in the other cases).
- Frozen P10 data-selection benchmark S1–S4 (`docs/P10_SELECTION_BENCHMARK.md`, PR #1533; run once in [p10-selection-bench](../reports/p10-selection-bench/), PR #1550): `select_subset` achieves highest Ψ on `4/4` tasks, test-MSE rank `2/3` on S1–S2 (k-center better) and `1/3` on S3–S4.
- Ridge k-DPP columns on the frozen P10 data-selection benchmark S1–S4 ([p10-selection-bench-dpp](../reports/p10-selection-bench-dpp/), PR #1621): DPP-MAP Ψ rank `2/5, 2/5, 2/5, 1/5`; k-DPP sampling mean Ψ exceeds Random on `4/4` tasks.

### Limitations

- Bounds are float64 bounds, not interval certificates; evaluation-set selection with a stated standard error ([Math] #1452) remains open in [capability matrix](CAPABILITY_MATRIX.md).

## GPU information primitives (P11)

### Method

- Float32 Gram search with certified float64 verification and finish for D-optimal multiplicative and away-step solvers ([P11 gate §246, §250, §253](P11_GATE.md)) and A-optimal multiplicative search ([§276](P11_GATE.md), PR #1931), plus cast-once float32 `F` hoisting and a float32 multiplicative-D inner loop (PR #1968); mixed-precision error bounds certify the final float64 iterate, not intermediate float32 steps.

### Measurements

- CPU float32 Gram search is **negative** at `m = 100,000, p = 10` (`tol = 1e-4`): multiplicative `gram="float32"` took `38.96 s` vs `31.64 s` for `float64` (`0.812×`, [p11-float32-multiplicative](../reports/p11-float32-multiplicative/summary.md)), and away-step `gram="float32"` took `8.014 s` vs `5.814 s` (`0.726×`, [p11-float32-away](../reports/p11-float32-away/summary.md)). For A-optimal multiplicative search (§276, PR #1931), float32 reaches parity on CPU; after hoisting the float32 cast of `F` once (PR #1968, CPU `m = 10⁵, p = 10, tol = 1e-4`), D multiplicative is `21.6 s` vs `22.7 s` (`1.05×`), A multiplicative stays at parity (`74.4 s` vs `72.6 s`), and D away remains negative (`9.07 s` vs `4.36 s`).
- Partial NVIDIA L4 same-host profile ([p11-profile-cuda](../reports/p11-profile-cuda/summary.md)): at `m = 10⁵`, CUDA beat CPU on multiplicative D (`2.62×`) and A (`7.51×`) and lost on away D (`0.75×`) and PDHG D/A (`0.70×` / `0.81×`); at `m = 10⁶` D, CUDA beat CPU on multiplicative (`3.90×`), away (`2.38×`), and mirror (`2.53×`), with float32 search + float64 verification taking `3.83 s + 0.020 s` (bound `0.999982`) on multiplicative D. The worker exited 137 on `10⁶` D-PDHG, leaving `10⁶` A, exchange, maximin, sensor, and subset rows `NOT_RUN`.
- Tesla T4 remaining-rows profile ([p11-profile-cuda-2](../reports/p11-profile-cuda-2/summary.md), PR #1942): `subset` (`6.463×`) and `sensor` (`4.959×`) are faster on CUDA; at `tol = 1e-6`, `10⁶` A finishes on CUDA in `25.875 s` (`away`) and `114.099 s` (`multiplicative`), while `mirror` and `pdhg` exceed `150 s`; pre-hoisting float32 D is slower than float64 on T4 (`0.617–0.940×`), `maximin:interior:200:4000:2` fails the element budget on CPU and CUDA, and `torch.compile` on PDHG is `NOT_COMPARABLE` (`RecursionError`).
- Tesla T4 A-optimal at `m = 10⁶` under default `tol = 1e-9` ([p5-cuda-a-1e6](../reports/p5-cuda-a-1e6/summary.md), PR #1965): `away` certifies `0.999999999035` in `81.59 s` (`6 704` iterations, `504.0 MiB` peak VRAM) and beats same-host CPU by `4.72×` at `m = 10⁵` (`33.63 s` vs `158.61 s`), while `multiplicative`, `mirror`, and `pdhg` exceed `600 s` at `10⁶` and pre-hoisting float32 Gram A shows no gain at `10⁵` (`1.001×`).

### Limitations

- Float32 Gram search gives at most modest CPU parity/gain (`1.05×` for cast-once multiplicative D); CUDA timings of the cast-once float32 path (#1968) remain to be measured.

## Differentiable design layers (P12)

### Method

- Implicit differentiation of exact/approximate D-optimal (`d_optimal_layer`, [P12 gate §248](P12_GATE.md)), entropic D-optimal (`entropic_d_layer`, [§249](P12_GATE.md)), matrix-free CG adjoint (`adjoint="cg"`, [§251](P12_GATE.md)), relaxation-rounding sensitivity bounds ([§252](P12_GATE.md)), and entropic A/I-optimal (`entropic_linear_layer`, [§255](P12_GATE.md)) layers.

### Measurements

- End-to-end gradient check ([p12-layer-demo](../reports/p12-layer-demo/summary.md)): autograd matches central differences to relative error `8.56e-11` (`θ ∈ {0.5, 2.0}`).
- Unrolled vs implicit differentiation ([p12-unrolled-vs-implicit](../reports/p12-unrolled-vs-implicit/summary.md)): implicit differentiation achieves relative gradient error `2.02e-08`–`7.88e-07` with `213–281 MiB` peak RSS up to `m = 10⁵, p = 10` (`0.034 s` backward), whereas unrolled differentiation reaches up to `2.88` relative error at 100 steps and skips 1,000/10,000 steps at `m = 10⁵` (`27.2–272 GB` estimated).
- Matrix-free CG adjoint is **negative** on CPU for `p ≤ 30` ([p12-cg-adjoint](../reports/p12-cg-adjoint/summary.md)): gradients agree with Woodbury to `8.30e-15`–`3.92e-14`, but backward takes `10.0×`–`26.1×` longer (`20.189 s` vs `1.102 s` at `m = 10⁵, p = 30`) with similar peak RSS (`1172.6` vs `1174.3 MB`) because the forward Newton pass still uses Woodbury.

### Limitations

- Previously, `d_optimal_layer` could certify a degenerate optimum when the computed duality gap rounded to zero under active-set ties or non-unique support; PR #1928 ([P12 gate §275](P12_GATE.md)) corrected the certificate check so positive gaps no longer round to zero and added degenerate-optimum tests, and PR #1957 ([§278](P12_GATE.md)) added one-sided directional derivatives at degenerate optima. Classical two-sided implicit derivatives remain undefined at degenerate optima.

## Decision-focused design (P13)

### Method

- Exact finite-state/action `evsi` ([P13 gate §254](P13_GATE.md)), Gaussian-linear `gaussian_evsi` (exact `J = 2`, smoothed reparameterised, and plain MC, [§256](P13_GATE.md)), and distributionally robust `worst_case_risk` / `robust_evsi` over TV and KL balls ([§261](P13_GATE.md)).

### Reference comparisons and measurements

- Frozen P13 cases (`P13-C1..C3`, [p13-decision-example](../reports/p13-decision-example/summary.md)): max-net-EVSI matches max-EIG on `P13-C1` (`2.233474`), and beats max-EIG by `+1.299939` net EVSI on `P13-C2` (`0.399939` vs `-0.900000`) and `+0.057431` on `P13-C3` (`-0.018960` vs `-0.076391`).
- Continuous pricing example ([p13-pricing](../reports/p13-pricing/summary.md)): without cost (`k = 0`), max-EVSI beats max-EIG by `1.4%` (`1.7958` vs `1.7715`); at cost `k = 0.1`, max-net-EVSI beats max-EIG by `+59.3%` (`0.9106` vs `0.5715`), and LBFGS recovers the global optimum on `16/20` (`k = 0`) and `19/20` (`k = 0.1`) starts.

- Refreshed robust EVSI brackets with both inner solvers ([p13-decision-example](../reports/p13-decision-example/summary.md), PRs #1891, #1910, #1930, #1955): TV uses the interior-point LP solver with best-bracket tracking (all 30 TV rows converge in `≤ 27` iterations, max width `0.000000`, down from `2 033` iterations on two rows) and KL uses the interior-point dual search (all 30 KL rows converge in `≤ 26` iterations, max width `0.000122`), cutting total script time from `152.12 s` to `16.00 s`. After subtracting cost, the best experiment stays `d0 (r=0), rep=1` on `P13-C1` and `d1 (p=6), rep=1` on `P13-C2`, but **changes on `P13-C3` in three of four ambiguity sets**: it remains `d0, rep=1` under TV `eps = 0.05` (`0.006588` vs `0.006001`) and switches to `d1, rep=1` under TV `eps = 0.1` (`0.088687` vs `0.032164`), KL `rho = 0.02` (`0.017224` vs `0.009843`), and KL `rho = 0.05` (`0.079742` vs `0.028842`).

### Limitations

- All 60 TV/KL brackets in `p13-decision-example` are now tight (`≤ 1.22e-4`), whereas `gaussian_evsi` remains exact only for `J = 2` actions (three or more actions remain open).

## Training-data selection (P14)

### Method

- Certified submodular logdet selection with token budgets (`select_subset_budget`, [P14 gate §258](P14_GATE.md)), group quotas (`select_subset_groups`, [§259](P14_GATE.md)), batched lazy/stochastic greedy (`select_subset_greedy`, [§263](P14_GATE.md)), and V-optimal selection ([P10 §219](P10_GATE.md)).

### Measurements

- Protocol v1 on BANKING77 / SmolLM2-135M ([p14-w87](../reports/p14-w87/summary.md)) was uninformative because the frozen-logit LoRA head did not learn: every method, including `full_pool` (`0.0140 ± 0.0028`), stayed near chance (`1/77 = 0.0130`). Protocol v2 ([p14-w87-v2](../reports/p14-w87-v2/summary.md)) replaced it with an L2-regularized L-BFGS linear probe (`full_pool` held-out accuracy `0.8263`) on the same cached features.

| Method | Held-out acc (`k = 500`) | Held-out acc (`k = 2000`) | Report |
|---|---:|---:|---|
| `random` (3 seeds) | `0.4985 ± 0.0163` | `0.7258 ± 0.0058` | [p14-w87-v2](../reports/p14-w87-v2/summary.md) |
| `diversity` (det.) | `0.0919` | `0.5948` | [p14-w87-v2](../reports/p14-w87-v2/summary.md) |
| `gradient` (det.) | `0.2847` | `0.5240` | [p14-w87-v2](../reports/p14-w87-v2/summary.md) |
| `logdet` (det.) | `0.1679` | `0.5240` | [p14-w87-v2](../reports/p14-w87-v2/summary.md) |
| `logdet_budget` (matched tokens; `random_budget`: `0.4956` / `0.7251`) | `0.3877` (`\|S\| = 844`) | `0.6172` (`\|S\| = 2519`) | [p14-w87-cost](../reports/p14-w87-cost/summary.md) |
| `logdet_groups` (77 clusters, 3 seeds; `lazy_groups`: `0.3830` / `0.6665`) | `0.3831 ± 0.0101` | `0.6663 ± 0.0148` | [p14-w87-groups](../reports/p14-w87-groups/summary.md) |
| `v_opt` (det.) | `0.2802` | `0.6036` | [p14-w87-v](../reports/p14-w87-v/summary.md) |

- **Plain conclusion:** random selection won on BANKING77 v2 at both `k = 500` and `k = 2000`; every information criterion tested (`logdet`, token budget, cluster quotas, and V-optimal) over-selected high-norm rows (`2.31×`–`3.71×` pool mean `‖x‖²`) and trailed `random` by `0.059`–`0.407`.
- Synthetic scaling to `m = 10⁶` (`d = 64, k = 100`, [p14-w86-scale](../reports/p14-w86-scale/summary.md)): `plain` finishes in `9.58 s` (`1.76 GB` RSS), `stochastic (η = 0.1)` in `4.68 s`, and `lazy` matches `plain` identically with `24.2×` fewer evaluations (`4.13M` vs `100.0M`) but slower wall time (`17.08 s`) on dense data.
- Gaussian sketch bounds ([p14-w86-scale](../reports/p14-w86-scale/summary.md)): on the full-rank `576`-dim BANKING77 pool, sketch dimensions `r ∈ {16, 64, 128}` give `ε ∈ [8.82, 46.13] ≥ 1`, so all §258 (f) distortion bounds are **void** and sketched objectives underestimate `f_true` by `31.9%`–`94.4%`.

### Limitations

- Certified submodular/V-optimal bounds guarantee objective value on the chosen feature matrix only, not downstream classification accuracy; sketch bounds are void whenever `r < rank(G)`.

## Multi-objective design (P15)

### Method

- Certified weighted and `ε`-constraint D–A fronts ([P15 gate §257, §260](P15_GATE.md)), cost–information fronts ([§262](P15_GATE.md)), robust (maximin) D–A fronts ([§264](P15_GATE.md)), adaptive D–E fronts ([§266](P15_GATE.md)), certified integer run-count rounding (`round_compound_design`, `integer_front_bound`, [§271](P15_GATE.md), PR #1904), and the Studio `/api/pareto` trade-off front (also exposed via MCP and the R bridge, PR #1894).

### Measurements

- Certified front tolerances: D–A adaptive front reaches `δ = 9.858e-04 ≤ 1e-3` in `11` solves with `0` dominance violations, and cost–information reaches `gap = 8.439e-03 ≤ 0.01` in `18` budgets ([p15-front](../reports/p15-front/summary.md)); robust D–A reaches `δ = 7.717e-03 ≤ 0.01` in `5` solves ([p15-robust](../reports/p15-robust/summary.md)); adaptive D–E reaches `δ = 9.665e-04 ≤ 1e-3` in `20` solves ([p15-de-front](../reports/p15-de-front/summary.md)).
- Exhaustive integer enumeration (`n = 9` on 3×3 grid, `24,310` multisets, `5,337` nonsingular, [p15-front](../reports/p15-front/summary.md)): `0` integer designs dominate any approximate front point beyond `1e-9` (max `ℓ`-space distance `0.017168`).

### Limitations

- Merged fronts certify continuous approximate designs (not integer run-count optima) in float64.

## Causal (P16) and quantum (P17) design

### Method

- Causal linear-Gaussian SCM covariances and certified continuous allocations for parameter (`intervention_allocation`, [P16 gate §265](P16_GATE.md)), graph (`graph_allocation`, [§267](P16_GATE.md)), and target-effect variance (`effect_allocation`, [§268](P16_GATE.md)), with frozen cases `P16-C1..C6` ([benchmarks/p16/README.md](../benchmarks/p16/README.md)); budgeted costs, certified integer rounding, exact discrete graph information, worst-case effect allocation, and exact posterior (`torchoed.causal_budget`, [§272–§273](P16_GATE.md), PRs #1927, #1950); hidden confounding with known error covariance (`torchoed.causal_confounding`, [§277](P16_GATE.md), PR #1954); and unknown-noise posterior (`nig_node_posterior`, [§279](P16_GATE.md), PR #1966).
- Quantum state tomography Fisher information and certified measurement allocation (`measurement_allocation`, [P17 gate §269](P17_GATE.md)), noisy/robust allocation (`noisy_measurement_fim`, `robust_measurement_allocation`, [§270](P17_GATE.md)) using the shared interior-point maximin search (PR #1926), and finite-shot Bayes-risk intervals and allocation ([§274](P17_GATE.md), PR #1949).

### Measurements

- P16 certified integer allocations under 3:1 intervention-to-observation costs (`200` seeds, [p16-costs](../reports/p16-costs/summary.md), PR #1952): relative rounding loss is `≤ 7.53e-5` across all cases; every certified policy beats `random` on Effect SE (`z = −4.9` to `−7.8`); `graph` beats `random` on `P16-C3` identical-class mass (`+0.0683 ± 0.0218`, `z = 3.14`), while `parameter` and `effect` trail `random` on `P16-C3` class mass (`z = −7.57`) because they allocate all budget to observational units.
- P16 Bhattacharyya surrogate vs exact discrete graph information (`500` replicate-cell instances, [p16-discrete-exact](../reports/p16-discrete-exact/summary.md), PR #1956): the surrogate allocation attains mean exact `I/I*` of `0.9973–0.9993` (`76%–93%` exact hits), while `L/I` averages `0.517–0.547`; a zero surrogate rounding loss certifies only `L`, not exact `I` (worst `I/I* = 0.9633`).
- P16 held-out `P16-C4` run once as-is (`5` seeds, [p16-heldout](../reports/p16-heldout/summary.md), PR #1929): `graph` and `random` separate the true class (`1.0000` vs `0.7500` for `observational`/`parameter`/`effect`), and `effect` does not beat `random` on realized 5-seed Effect SE (`0.0540 ± 0.0648` vs `0.0412 ± 0.0447`).
- P16 end-to-end 3-stage workflow (`1 000` replicates, [p16-effect-workflow](../reports/p16-effect-workflow/summary.md), PR #1967): posterior calibration holds across all `12` case-policy pairs (`|z| ≤ 2.18`), empirical `1.96 sd` coverage is `0.937–0.960`, and `adaptive` reduces mean posterior variance vs `uniform` on every case (`−0.010243` on C1, `−0.040584` on C2, `−0.013797` on C3) — **meets the P16 exit criterion**.
- P16 / RQ2 surrogate regret and posterior-robust rate allocation: [P16 gate §296–§297](P16_GATE.md) surrogate-regret certificates (PR #2080); two-stage surrogate report (PR #2082); `K = 2` skewed-prior sweep finds `min r = 0.262` and pre-registered `P4 MISS` (PR #2096); [§298](P16_GATE.md) and [§300](P16_GATE.md) `graph_posterior_rate_allocation` (PR #2109); `K = 3` skewed-prior sweep verifies certificates in all `600` cells with `min r̂ = 0.452` (PR #2113).
- P17 worst-case quantum allocation via the shared interior-point search (PR #1926): converges on `20/20` instances in `≤ 7` iterations (against `6/20` and up to `2 000` iterations without convergence before). Under realistic noise ([p17-noisy-allocation](../reports/p17-noisy-allocation/summary.md), PR #1951), worst-case gains over `uniform` are `0.3%–3.1%` (average up to `6.8%`), `nominal` is worse than `uniform` in the worst case on every `tilt` level, and `N = 3 000` simulation matches exact `N·MSE` — together with §274 (PR #1949), this **meets the P17 exit criterion** (simulator-only).
- Simulated single-qubit and two-qubit tomography ([p17-tomography](../reports/p17-tomography/summary.md)): for interior state `r_a = (0.3, −0.2, 0.5)`, the theoretical A-optimal gain is `0.3%` (`7.8387` vs `7.8600`) and `two_stage` does not beat `uniform` beyond 2 SE (`−0.3σ` to `+1.1σ`); for near-pure `r_b = (0, 0, 0.95)`, `two_stage` beats `uniform` (`+3.8σ` to `+7.2σ` noise-free; `+2.6σ` to `+4.4σ` at `η = 0.1, N ≥ 3000`; within 2 SE at `η = 0.1, N = 300`); on the two-qubit Werner state (`p = 0.8, N = 9000`), Fisher-scoring `N·MSE` matches `tr M⁻¹` (`75.53 ± 0.68` vs `75.53` A-optimal; `77.85 ± 0.72` vs `78.14` uniform; `tr J⁻¹ = 13.08`).

### Limitations

- P16 certificates bound continuous surrogates (Jensen `U_2`, Bhattacharyya `L`, first-order effect variance `v`) assuming known DAG/parameters (or known candidate parameters for §267); `P16-C6` (nonlinear) remains `NOT_RUN`. P17 §269 certificates assume a known target state and fixed noise channel; §270 worst-case bounds cover a finite candidate state set and all quantum results are simulator-only.

## Certified designs at m = 10⁶ (Phase S RQ3)

### Method

- Active-set `maximin_design(method="interior")` with full-set [P3 gate §161–§162](P3_GATE.md) certificates; CPU sub-solves for CUDA inputs (PR #2094); `scan="float32"` certificate scans with [§253](P3_GATE.md)/[§276](P3_GATE.md) certified intervals (PR #2098); [§299](P3_GATE.md) safe candidate screening for maximin D (PR #2111); [§301](P3_GATE.md) A-optimal screening in `screen_kiefer` (PR #2122); frozen S1 benchmark inputs with Linux x86-64 hashes (`benchmarks/s1/`, PR #2097).

### Measurements

- CPU S1 baseline (PR #2097): `S1-M2` certifies in `70.2 s` (D) and `144.3 s` (A); on `S1-A3` (A, `m = 10⁶`), no method certified at `screen_every=0`.
- CUDA Tesla T4 baseline and `scan="float32"` verdict (PR #2112): `1.23×` speedup on D and `1.01×` on A, with A wall time dominated by local solves.
- Supporting profiles and screening checks: maximin time split at `m = 1 000 001` (PR #2081); A local-solve comparison (PR #2095); [§299](P3_GATE.md) screens `0` candidates at `K = 60` (PR #2111); [§301](P3_GATE.md) leaves `S1-A2`/`S1-A3` iteration counts unchanged (PR #2122 handoff).

### Limitations

- [Math] #2106/#2117: no `λ`-weighted safe deletion rule exists in general at positive gap (explicit two-scenario counterexample).
- Frozen `benchmarks/s1/` input hashes are host-dependent (Windows/AMD AVX2 `torch.exp` differs by 1 ULP from Linux x86-64 Intel AVX-512/Colab).

## How to cite

Cite [TorchOED, repository and version history](https://github.com/JohnnyZPiggy/TorchOED), version **0.10.0** (tag `v0.10.0`), with the commit SHA used for the experiment.
