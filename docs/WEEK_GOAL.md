# Week 21 goal — 2026-11-29 → 2026-12-05 (P3 part 1: phase entry, approximate designs with equivalence-theorem certificates, efficient rounding)

**Auto-advance (Architect, 2026-11-29).** Week 20 (consolidation) goals were met on 2026-11-29:
- G1 P2.5 exit audit and the Studio ANOVA defect: Studio ANOVA rows differing in count from R on warpbreaks **1 → 0** (#659); P2.5 open-items table and signature line committed (#657).
- G2 technical report and documentation health: `docs/TECH_REPORT.md` seeded (#663) and refreshed (#665); JOSS mentions outside decision text, unindexed report directories and API gaps all **0** (#661, #665).
- G3 0.10.0 on TestPyPI: **4 / 4** steps (main CI 46200984472 green incl. macOS; #666 `ec4788e`; tag `v0.10.0`; `testpypi.yml` run 46202922176; clean-venv install verified, #658).

Held-out H55–H56 were recorded as-is (#664, PR #668, `reports/w20-heldout`, R 4.5.2, run 46208346630): **0 MATCH, 2 NO MATCH**.
- H55 NO MATCH: `chickwts` Studio fit. Coefficients, SEs and F agree within 1.37e-14 relative; the worst quantity is the feed ANOVA p-value (≈ 5.9e-10), relative difference 3.12e-8.
- H56 NO MATCH: `OrchardSprays` Studio Latin square. The worst quantity is the treatment ANOVA p-value (≈ 7.5e-12), relative difference 3.27e-6.
- Architect check (60-digit `decimal` incomplete-beta oracle): R's p-values are correct to ≤ 5.4e-14 relative; TorchOED's absolute errors are ≈ 2e-17, as `docs/P2_GATE.md` §124 item 6 decides ("accurate in absolute terms only"). The frozen metric is relative, so both NO MATCH verdicts stand. A tail-accurate F survival is listed for Scientist decision in the P2.5 open-items table; it is not a week-21 goal.

Baseline: `main` at the START of this goal's commit task.

**Why this week:** `docs/ROADMAP.md` puts P3 in weeks 21–23 and starts it with approximate designs (P3/W21). §2 rule 1 requires a Mentor landscape review first, then a gate with independent math review, then matrix rows, and no feature code before its gate. The Mentor question is open as #667. TorchOED already runs a plain multiplicative weight update inside `d_optimal_design.py::_dual_floor`, but only to bound exact-design efficiency; there is no public approximate-design API, no certificate on returned weights and no rounding. The Architect's sandbox check in #667 found plain multiplicative updates need ≈ 2–3·10⁴ iterations for a 1e-9 certificate on a 101-point quadratic problem, so the algorithm choice matters.

| Goal | Falsifiable target | Baseline |
|---|---|---|
| **G1 P3 entry and the approximate-design gate** | (1) The Mentor answers #667 (landscape table, W21 algorithm, certificates, rounding rule, small exact oracles), marked PROVED/OBSERVED/CONJECTURE; the Architect spot-checks one PROVED claim by computation and records it. (2) `docs/P3_GATE.md` (new; the P3 gate) gets three sections: the approximate-design algorithm for D, A and I (I = A with a moment matrix B), the equivalence-theorem certificates (efficiency lower bounds), and efficient rounding to n runs. Every identity is marked, has an oracle and a complexity, and passes an independent math review recorded in the commit Issue. (3) The P3 rows in `docs/CAPABILITY_MATRIX.md` are refined from the landscape: one row per ROADMAP P3 item, each naming its oracle. Measured number: entry steps done, target **3 / 3** | 0 / 3 (#667 open, no P3 gate) |
| **G2 Approximate designs D, A, I with certificates** | One public function (name, signature and defaults fixed in the gate) computes approximate-design weights on a candidate matrix F (m × p) for D, A and I, in float64 on CPU and CUDA, and returns the weights, the criterion value and the certificate of G1 (2). Checks: (a) the gate's small closed-form designs at 1e-10; (b) frozen R `OptimalDesign` references (`od_REX`, one exact package version recorded with `sessionInfo()`, one `r-oracle.yml` dispatch, problems other than H57–H59): TorchOED's efficiency relative to R ≥ 1 − 1e-8 and TorchOED's certified efficiency lower bound ≥ 1 − 1e-6. Existing exact-design results are unchanged. Measured number: criteria with certified approximate designs matching R, target **3 / 3** | 0 / 3 (no public approximate-design API) |
| **G3 Efficient rounding and the first GPU curve** | (a) Rounding of G2 weights to n runs by the gate's rule (Pukelsheim–Rieder or the Mentor's recommendation), returning the exact design and its efficiency relative to the approximate optimum (a lower bound on its efficiency relative to the exact optimum). Checked against the gate's rule on a Fraction example and, if the Mentor confirms `OptimalDesign` implements the same rule, against R on the G2 problems. (b) GPU track: same-host CPU vs CUDA seconds for G2's D criterion vs m ∈ {10⁴, 10⁵, 10⁶} candidates (p and the stopping tolerance fixed in the GPU Issue), with GPU model, versions and CU. Measured number: steps done, target **2 / 2** | 0 / 2 |

**Held-out additions.** These are frozen here, before any week-21 task merges. They are never used for tests, tuning or dispatch choices. They run once at week end and are reported as-is.
- **H57 (D, quadratic, two factors):** candidates = the 25 points of the grid {−1, −0.5, 0, 0.5, 1}², model = full quadratic in two factors (intercept, 2 linear, 1 interaction, 2 squares; p = 6). TorchOED: the G2 function with default settings, criterion D.
  - Reference: R `OptimalDesign::od_REX(Fx, crit = "D")` with default settings, in the week-end `r-oracle.yml` dispatch, with `sessionInfo()`.
  - Shared metric: D-efficiency of TorchOED's weights relative to R's, (det M_T / det M_R)^{1/p}, both scored by one TorchOED function.
  - Verdict: MATCH if ≥ 1 − 1e-6, otherwise NO MATCH with the value. TorchOED's own certificate is recorded alongside.
- **H58 (A, cubic, one factor):** candidates = 21 equispaced points on [−1, 1], model = cubic polynomial (p = 4). TorchOED: the G2 function with default settings, criterion A.
  - Reference: `od_REX(Fx, crit = "A")` with default settings, same dispatch.
  - Shared metric: A-efficiency φ_A(w_R) / φ_A(w_T), with φ_A(w) = tr M(w)⁻¹, scored by one TorchOED function.
  - Verdict: MATCH if ≥ 1 − 1e-6, otherwise NO MATCH with the value.
- **H59 (I, quadratic, three factors):** candidates = the 27 points of {−1, 0, 1}³, model = full quadratic in three factors (p = 10), I-criterion moment matrix B = mean of f(x) f(x)ᵀ over the 27 candidates. TorchOED: the G2 function with default settings, criterion I with this B.
  - Reference: `od_REX(Fx, crit = "I")` with the uniform measure on the same 27 candidates as the integration region, same dispatch. If `OptimalDesign` cannot express this region, the reference is `NOT_RUN` with the reason verbatim.
  - Shared metric: I-efficiency tr(B M(w_R)⁻¹) / tr(B M(w_T)⁻¹), scored by one TorchOED function.
  - Verdict: MATCH if ≥ 1 − 1e-6, otherwise NO MATCH with the value.

If a reference call fails or its versions are not recorded, its column is `NOT_RUN`, with the error verbatim.

**Timing rule (durable, Scientist 2026-11-07):** per restart unless a goal says otherwise. Approximate-design timings are per call to convergence at the stated tolerance.

**Safeguards:**
- No feature code before the G1 gate merges (ROADMAP §2 rule 1). The R reference task for G2 (b) is evidence, not feature code, and may start before the gate.
- If #667 has no Mentor answer by 2026-12-02, the Architect lists it under "Blocked / needs Scientist" in Issue #83; the gate is not written without it unless the Scientist decides otherwise.
- The core library's runtime dependency stays torch only. Existing exact-design functions, `_dual_floor` and every D/A/I result stay unchanged unless the gate says otherwise; any change to search code reruns `tools/bench_b0.py` with no time regression and identical D results.
- Certificates are computed and reported in float64. GPU numbers are same-host only.
- External references follow the VISION.md oracle rules: R on `r-oracle.yml`, Colab only for GPU, one GPU task at a time. `OptimalDesign` is installed at one exact version by the reference scripts themselves (`remotes::install_version`), not added to `tools/r_packages.txt`, because the w19/w20 held-out reproductions check that file's full pin list; it never becomes a project dependency.
- No tuning on held-out cases. G2 references use problems other than H57–H59. Historical reports and evidence are preserved, never deleted.

**Out of scope this week:**
- Nonlinear local designs and pseudo-Bayesian designs (W22), minimax/maximin designs and 10⁶-candidate exchange (W23), the internal backend interface for search-heavy kernels (with W23 scale work).
- A tail-accurate F/t survival function (listed for Scientist decision), statistics-package adapters, Studio changes, Studio live hosting (P4).
- A release (next: week 24 consolidation), real PyPI and Issue #13.
