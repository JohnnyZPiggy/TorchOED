# Week 20 goal — 2026-11-28 → 2026-12-04 (CONSOLIDATION: P2.5 exit audit and the Studio ANOVA defect, technical report and documentation health, 0.10.0 TestPyPI)

**Auto-advance (Architect, 2026-11-28).** Week 19 (P2.5 part 3) goals were met on 2026-11-28:
- G1 Studio design workflow: **10 / 10** steps on E1 `rsm::ChemReact` and E2 `nlme::Oats`, every value equal to the direct library call (#622, #626).
- G2 Studio analysis workflow and demo: **6 / 6** API steps (#628, #645; E2 profile via `predict_reml`, §146–§148, #640); replay demo on the docs site; run-locally guide (#633). Live hosting moved to P4 (Scientist decision 2026-11-28, 2A).
- G3 bootstrap intervals and batched fits: **3 / 3** (#619, #633; GPU measurement `reports/w19-bootstrap-gpu`, CPU stays the default).

Held-out H52–H54 were recorded as-is (#649, PR #651, `reports/w19-heldout`, R 4.5.2, run 46161805372): **2 MATCH, 1 NO MATCH**.
- H52 NO MATCH: `ToothGrowth`, `len ~ supp * factor(dose)` through Studio. Coefficients and SEs agree within 3.9e-15 relative, but Studio's ANOVA has 5 one-df rows (one per dummy column) while R `anova` has 3 terms (df 1, 2, 2). The metric is undefined on unequal lengths.
- H53 MATCH: `PlantGrowth` Studio profile, max relative 1.55e-15.
- H54 MATCH: `cars` residual bootstrap with R's frozen indices, max relative 8.75e-15.

Baseline: `main` at the START of this goal's commit task.

**Why this week:** week 20 is a consolidation week (VISION.md weekly cadence), so it adds no new features. The P2.5 exit evidence in VISION.md asks for analysis results matching R on published examples and Studio running end to end with automated workflow tests and a hosted demo. H52 found a real defect: Studio's `/api/fit` passes one term per model column to `fit_least_squares`, so a factor with more than two levels, or its interactions, is not tested as one term the way R `anova` and JMP's effect tests do. The library already supports grouped terms (`terms=`, §123–§124). The fix belongs to this week because it is a correctness fix in existing Studio code, not a new capability. The Scientist also decided on 2026-11-28 to drop the JOSS paper in favour of a living technical report (VISION.md, Publication), and `docs/ROADMAP.md` asks every minor release to update `docs/TECH_REPORT.md`, which does not exist yet. The last release was 0.9.0 (week 16); weeks 17–19 added the analysis functions and the Studio package.

**Architect check (2026-11-28, sandbox, NumPy/SciPy dev reference on `reports/w19-heldout/ToothGrowth.csv`):** type I sequential F tests with grouped column blocks (supp: 1, dose: 2, supp:dose: 2) give F = 15.571979452497196, 91.99996489286707, 4.106991094022512, equal to R's 15.5719794524972, 91.9999648928671, 4.10699109402252 at ≤ 1e-14 relative. So grouping the existing columns into terms is enough; no new statistics are needed.

| Goal | Falsifiable target | Baseline |
|---|---|---|
| **G1 P2.5 exit audit and the Studio ANOVA defect** | (a) Studio `/api/fit` (least-squares path) passes grouped `terms=` to `fit_least_squares`: one term for the block columns, one per factor (all its dummy columns), one per squared term, one per interaction of two factors (all its product columns). Columns and coefficients are unchanged. Check: on `reports/w17-lm-published/warpbreaks.csv` with `breaks ~ wool + tension` (Studio model `linear`, two categorical factors), the Studio ANOVA df, SS, F and p equal the direct `fit_least_squares` call with the same grouped terms, and match the frozen R `anova` in `reports/w17-lm-published/r.json` at 1e-8. The existing E1/E2 Studio tests stay green unchanged. (b) One table "P2.5 open items for Scientist decision" in `docs/CAPABILITY_MATRIX.md` lists every P2.5 row or cell still ◐, ❌ or NR, with the missing evidence, the reason and the week that would close it. It covers at least the statistics-package adapters row (PyStatistics BUILD, no adapter built) and Studio live hosting (P4, 2A). (c) One line in the matrix names the P2.5 signature evidence on a published example, from merged reports only, or "not shown" stated as-is. Measured number: Studio ANOVA rows that differ in count from R on warpbreaks, target **0**; P2.5 rows neither complete nor listed, target **0** | Studio passes one term per column (`server.py`, H52); no P2.5 open-items table; no P2.5 signature line |
| **G2 Technical report and documentation health** | (a) `docs/TECH_REPORT.md` (new; one file) is the living technical report seed: scope and the four signatures, methods with links to the gate sections, the certificate statements, the external-oracle evidence table (one row per published example matched, with report links), the full held-out record H1–H56 with verdicts as recorded (NO MATCH and NOT_RUN kept), the GPU measurements recorded so far (same-host only), and a "how to cite" line pointing to the repository. Every number cites a merged report or PR. (b) JOSS wording is replaced by the technical report everywhere outside historical reports: the matrix row `JOSS paper` becomes the technical-report row (v1 on arXiv at 1.0, Scientist decision 2026-11-28), and README/website say the same. (c) `reports/README.md` indexes every directory under `reports/`. (d) `website/api.md` lists every name in `torchoed.__all__`, checked once by a throw-away script whose output goes in the handoff. Measured number: JOSS mentions outside `reports/` and the VISION/ROADMAP decision text + unindexed report directories + exported names missing from the API page, target **0**; `docs/TECH_REPORT.md` present with the H1–H56 table | no technical report; JOSS row in the matrix; 106 entries under `reports/` vs 99 index rows; API gaps counted by the G2 task |
| **G3 Release 0.10.0 on TestPyPI** | Steps: (1) one fully green CI run on `main`, including `test (macos-latest, …)`, recorded by run id; (2) version 0.10.0, with the CHANGELOG `Unreleased` section becoming `[0.10.0]` and `docs/TECH_REPORT.md` updated for the release; (3) the `testpypi.yml` workflow publishes `torchoed` 0.10.0; (4) a clean-venv install from TestPyPI runs `examples/cpu_quickstart.py` and one analysis guide snippet (`fit_least_squares` + `residual_bootstrap`), and the outputs are recorded. The Engineer pushes the tag in an Engineer task; `torchoed-studio` stays installed from the repository. Measured number: release steps done, target **4 / 4** | 0 / 4 (0.9.0 on TestPyPI) |

**Held-out additions.** These are frozen here, before any week-20 task merges. They are never used for tests, tuning or dispatch choices. They run once at week end and are reported as-is. H52 is not re-run; its NO MATCH stays in the record.
- **H55 (Studio one-way fit, published data):** R `datasets::chickwts` (71 rows, `weight ~ feed`, 6 feeds), exported to CSV by `r-oracle.yml` in the week-end dispatch. Through the Studio JSON API with default settings: import the CSV, fit with `feed` as one categorical factor (Studio model `linear`).
  - Reference: R `lm(weight ~ feed)` + `anova` from that dispatch, with `sessionInfo()`.
  - Shared metric: max relative difference over coefficients, SEs, and the ANOVA F and p values.
  - Verdict: MATCH if ≤ 1e-8, otherwise NO MATCH with the worst quantity.
- **H56 (Studio Latin square, published data):** R `datasets::OrchardSprays` (64 rows, 8 × 8 Latin square), exported in the same dispatch. Through the Studio JSON API with default settings: import, fit `decrease ~ factor(rowpos) + factor(colpos) + treatment` as three categorical factors (Studio model `linear`).
  - Reference: R `lm(decrease ~ factor(rowpos) + factor(colpos) + treatment)` + `anova`, with `sessionInfo()`.
  - Shared metric: max relative difference over coefficients, SEs, and the ANOVA F and p values.
  - Verdict: MATCH if ≤ 1e-8, otherwise NO MATCH with the worst quantity.

If a reference call fails or its versions are not recorded, its column is `NOT_RUN`, with the error verbatim.

**Timing rule (durable, Scientist 2026-11-07):** per restart unless a goal says otherwise.

**Safeguards:**
- No new public functions or keywords in `torchoed`; no new Studio endpoints. Refactors keep every behaviour test and every D/A/I result unchanged. Any change to search code reruns `tools/bench_b0.py`, with no time regression and identical D results.
- The G1 fix is checked on non-held-out data only (warpbreaks, frozen in `reports/w17-lm-published`). H55–H56 are frozen above before the fix merges.
- Matrix, checklist and technical-report statuses cite merged reports or PRs only. Open-items entries are proposals: a row counts as deferred only after a Scientist signal.
- Studio depends on `torchoed` and the standard library only and adds no numerical code of its own.
- External references follow the VISION.md oracle rules: R on `r-oracle.yml`, Colab only for GPU, one GPU task at a time.
- No tuning on held-out cases. Historical reports and evidence are preserved, never deleted.
- Releases and tag pushes are Engineer tasks. Real PyPI waits for the Scientist.

**Out of scope this week:**
- New capabilities, including P3 work (approximate designs start in week 21 after the Mentor landscape review and gate), Studio live hosting (P4), browser automation tests (with the hosted Studio, P4), mobile packaging (P6).
- A `torchoed-studio` release on TestPyPI.
- Statistics-package adapters (the open-items table records the decision needed).
- arXiv submission (week 28, needs the Scientist), any journal or conference submission.
- Deferred P2+ items (Scientist 2026-11-21), real PyPI and Issue #13.
