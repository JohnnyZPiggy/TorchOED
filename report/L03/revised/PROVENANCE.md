# Provenance, Blocker Analysis, and Journal-Fit Audit — L03 (`report/L03/revised/`)

**Outcome:** **BLOCKED-with-draft** (compact *Statistics and Computing*-style technical report compiled with portable `article.cls`; all originals in `report/L03/` preserved byte-identical).
**Provisional profile:** *Statistics and Computing* (Springer Nature; hybrid journal, subscription route without mandatory APC). This is an internal editorial revision inside the repository, **not** a submission, venue commitment, M7 promotion, authorship decision, arXiv posting, or editor contact.

---

## Blocker (why BLOCKED-with-draft)

Three concrete blockers prevent a defensible standalone journal submission from the merged evidence at `58e1aeb470dace46cf84c7db9789c9973fe794d0`:

1. **Consolidation and companion-manuscript absorption:** `docs/PAPER_PIPELINE.md` records `"L03 and L16 remain consolidated into L07"`. Candidate claims **H1** (decision preservation at stated cost; `AUDIT.md` verdict `PARTIAL`) and **H3** (empirical CPU/CUDA trade-offs; `PARTIAL`) are already absorbed by `report/L07/revised/main.tex` (merged `ad8a5f10`, Proposition 4 `prop:lazy-env` and Table 2, with Appendix C of `report/L07/main.tex` holding extra float32/GPU studies) and by the companion flagship `paper/main.pdf` (Sections 6.2 and 6.6, Tables 2 and 6) and `paper/supplement.pdf` (Section S2.6).
2. **Unformalised vendor-kernel rounding assumptions on H2:** The sole candidate claim rated `PLAUSIBLY NEW` in `report/L03/AUDIT.md` (**H2**: a-priori float32 sensitivity intervals in `docs/P11_GATE.md` §253/§276 with zero per-candidate float64 work in `maximin_design(scan="float32")`) relies on stated rather than proved backward-error assumptions for vendor BLAS/CUDA kernels (`report/L03/README.md`, `docs/P11_GATE.md` §253, §276).
3. **Modest or negative empirical mixed-precision returns:** Across merged benchmarks, float32 `away` D is slower than float64 on T4 (`1.290–1.991×` wall ratio, PR #1993) and CPU (`0.97–0.99×` speedup, PR #2046); `scan="float32"` yields only `1.01×` on S1-M2 A and `1.15–1.23×` on S1-M2 D (with changed iteration counts: 121→82 CUDA, 159→87 CPU, PR #2112); restricted intermediate scans are slower (`1.150×`, PR #2139); and §307 certification is a slowdown (`7.6 s` vs `5.3 s` on S1-A2; `67.6 s` vs `50.3 s` on S1-A3, PR #2199), with S1-A2 §321 still a `1.217×` MISS (`11.74 s` vs `9.65 s`, PR #2265). A human Scientist decision is required on whether H2 justifies standalone completion (M2–M4) or remains consolidated into L07/L18.

---

## 1. Step 1 — Journal-Fit Audit (checked 2027-01-02 UTC)

- **Journal:** *Statistics and Computing* (Springer Nature).
- **Official URLs:**
  - Journal homepage / Aims & Scope: https://link.springer.com/journal/11222
  - Submission Guidelines: https://link.springer.com/journal/11222/submission-guidelines
  - Open Access / Subscription Options: https://link.springer.com/journal/11222/how-to-publish-with-us
  - Springer Nature LaTeX template (`sn-jnl`): https://www.springernature.com/gp/authors/campaigns/latex-author-support
  - Springer Nature Editorial Policies (AI, Preprints): https://www.springer.com/gp/editorial-policies
- **Date checked:** 2027-01-02 UTC.
- **Article type:** Original Research Paper (compact technical report format here due to BLOCKED-with-draft).
- **Length limit:** No strict hard page ceiling; concise methodological and computational contributions typical (this technical draft is **6 pages**).
- **Abstract / Keywords rules:** Abstract 150–250 words (measured: 229 words); 4–6 keywords (5 included).
- **LaTeX template / class:** Springer Nature recommends `sn-jnl.cls`; because `sn-jnl.cls` is not installed on the local MiKTeX host (nor guaranteed in CI TeX Live), portable `\documentclass[11pt]{article}` with `natbib` (`plainnat`, pointing unchanged to `../references.bib`, 14/14 verified entries cited) is used for clean compilation.
- **Preprint / prior publication policy:** Springer Nature permits prior posting on non-commercial preprint servers and institutional/code repositories with disclosure at submission (`[HUMAN: confirm disclosure wording]`).
- **Generative-AI policy:** AI tools cannot be listed as authors; substantive AI use must be disclosed in the manuscript; human authors retain full responsibility. Non-attestation placeholder kept.
- **Open-access route and mandatory fees:** Hybrid journal; traditional subscription publishing carries **no mandatory APC** (Open Choice OA carries an APC unless covered by an institutional transformative agreement; `[HUMAN: confirm route]`).
- **Aims & scope fit:** *Statistics and Computing* covers computational statistics, numerical linear algebra for statistics, and algorithmic methodology; mixed-precision and certified lazy screening for OED fits the journal's scope if standalone blockers are ever resolved.

---

## 2. Basis and Evidence Cut-Off

- **Base `main` SHA:** `58e1aeb470dace46cf84c7db9789c9973fe794d0`
- **Basis files (all originals in `report/L03/` kept byte-identical):**
  - `report/L03/README.md` — git blob `4c104d6e6e22076764beaaea60224e6e6999a638`
  - `report/L03/AUDIT.md` — git blob `3e1167c2a73ca8f75fb79acc42a683626b7ce406`
  - `report/L03/references.bib` — git blob `2c0827b646c5f551e231b2676a12abf8f17da531`
- **Merged evidence cited (exact PR titles and merge SHAs):**
  - PR #1942 (`6b068382`): *bench(p11): CUDA profile remaining rows, float32 D away/mult, maximin interior, compile (#1705)* — `reports/p11-profile-cuda-2/summary.md`
  - PR #1993 (`cb1db8f7`): *bench(p11,p5): float32 cast-once D/A search on CUDA at 1e5/1e6, tol 1e-6 (#1969)* — `reports/p11-cuda-float32-cast/summary.md`
  - PR #2046 (`8e95ca55`): *bench(s,rq3): frozen same-host CPU baseline and float32 workload (#2014)* — `reports/s1-cpu-baseline/summary.md`
  - PR #2098 (`c61233ac`): *feat(p11,p3): maximin_design(scan='float32') with §253/§276 intervals (#2087)* — `docs/P11_GATE.md` §246/§250/§253/§276, `tests/test_maximin_float32_scan.py`
  - PR #2112 (`e81c523a`): *reports(s,s1,p5,p11): frozen S1 CUDA baseline and float32 scan verdict (#2089)* — `reports/s1-baseline-cuda/summary.md`
  - PR #2139 (`e6eecdce`): *reports(s,rq3,p3): S1 maximin restricted intermediate scans (#2126)* — `reports/s1-maximin-restricted/summary.md`
  - PR #2187 (`31775e4f`): *feat(p3): gates §310/§311 and certified lazy maximin skip test (#2176)* — `docs/P3_GATE.md` §310–§311, `tests/test_maximin_lazy_certified_311.py`
  - PR #2199 (`5291bf80`): *feat(p3,p5): use §307 float64 margins in lazy A scan (#2147)* — `docs/P5_GATE.md` §307, `docs/CAPABILITY_MATRIX.md` P3 row
  - PR #2204 (`477172fa`): *reports(s1,p5): certified §311 lazy maximin skip GPU/CPU (#2185)* — `reports/s1-certified-lazy-gpu/summary.md`
  - PR #2265 (`fcc6b15e`): *feat(p3,p5): gate §321 + certified SVD bound for §307 lazy A step factor (#2255)* — `docs/P5_GATE.md` §321, `CHANGELOG.md`

---

## 3. Build, Pairing, and Digests

- **Build command (in `report/L03/revised/`):** `pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex`
- **Engine version:** `MiKTeX-pdfTeX 4.21 (MiKTeX 25.4)`.
- **Build diagnostics:** 0 warnings, 0 undefined or multiply-defined references/citations, 0 overfull `\hbox`.
- **Page count:** **6 pages**.
- **File digests (committed LF blobs, verified via `git show HEAD:<path>`):**
  - `report/L03/revised/main.tex`: `f66423d5d7c63e69a381749a46e82a1b2b058cdd6e2dfe1b817aea76da2b7048` (19,239 bytes)
  - `report/L03/revised/main.pdf`: `8345498d0a85812ee0bb2d2a218e106f4c8521569973bc2db1d87d0fe035152a` (353,976 bytes, 6 pages)

---

## 4. Claim Table (`report/L03/README.md` + `report/L03/AUDIT.md` → `revised/main.tex`)

| Candidate Claim | `AUDIT.md` Verdict | Location in `revised/main.tex` | Evidence Class |
|---|---|---|---|
| **H1:** Decision preservation at stated cost (float32/lazy scan + float64 certificate, no false skip; §307 slowdown `7.6 s` vs `5.3 s` S1-A2, `67.6 s` vs `50.3 s` S1-A3; §321 tightening) | `PARTIAL` (absorbed by L07 Prop 4 & L18 §6.2/§S2.6) | §2 (`prop:summary`(b), Table 1), §3 (Table 2, item 1) | PROVED gates (`P3_GATE` §310–§311, `P5_GATE` §307/§321, conditional) + merged measurements (#2199, #2265) |
| **H2:** A-priori float32 sensitivity intervals with zero per-candidate float64 work (`maximin_design(scan="float32")`, §246/§250/§253/§276) | `PLAUSIBLY NEW` (vendor-kernel rounding assumptions unformalised) | §2 (`prop:summary`(a), Table 1), §4 (`sec:limitations`) | PROVED gates (`P11_GATE` §246/§250/§253/§276, conditional on stated kernel models) |
| **H3:** Measured CPU/CUDA trade-offs including negative results (away f32 slowdown, restricted-scan slowdown, modest S1-M2 gains) | `PARTIAL` (absorbed by L07 & L18 §6.6) | §3 (Table 2, items 2–3) | Merged measurements (#1942, #1993, #2046, #2112, #2139, #2204) |
| **Literature (14 verified works)** | 14 verified DOIs/arXiv IDs, 0 `NOT_VERIFIED` | §1 (`sec:intro`), §4 (`sec:limitations`), References (14/14 cited) | Literature |

---

## 5. Open `[HUMAN: ...]` Items

- `[HUMAN: decide whether L03 remains consolidated into L07/L18 or is revived for standalone M2–M4 completion around H2]`
- `[HUMAN: author names, affiliations, date, funding, competing interests]`
- `[HUMAN: confirm AI model versions, human review, editing, and full responsibility in the Generative-AI declaration]`
- `[HUMAN: if ever pursued, switch portable article.cls to Springer sn-jnl.cls and confirm subscription vs. Open Choice OA route]`
