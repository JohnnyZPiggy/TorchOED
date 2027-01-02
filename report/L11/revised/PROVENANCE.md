# Provenance and Journal-Fit Audit — L11 (`report/L11/revised/`)

**Provisional profile:** *Statistics & Probability Letters* (Elsevier; Letter). This is an internal editorial revision inside the repository, **not** a submission, venue commitment, M7 promotion, authorship decision, arXiv posting, or editor contact.

---

## 1. Step 1 — Journal-Fit Audit (checked 2027-01-02 UTC)

- **Journal:** *Statistics & Probability Letters* (Elsevier, ScienceDirect).
- **Official URLs:**
  - Journal homepage / Aims & Scope: https://www.sciencedirect.com/journal/statistics-and-probability-letters
  - Guide for Authors: https://www.sciencedirect.com/journal/statistics-and-probability-letters/publish/guide-for-authors
  - Elsevier LaTeX instructions: https://www.elsevier.com/latex
  - Elsevier Generative AI Policy for Journals: https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals
  - Elsevier Article Sharing / Preprint Policy: https://www.elsevier.com/about/policies-and-standards/sharing
- **Date checked:** 2027-01-02 UTC.
- **Article type:** Short communication / Letter.
- **Length limit:** Strictly limited to **6 published journal pages** (approximately 13 double-spaced typed pages), including references, figures, and tables.
- **Abstract / Highlights / Keywords rules:**
  - **Abstract:** Concise, factual, unsectioned single paragraph (typically ≤ 200–250 words), without unreferenced citations or uncommon abbreviations.
  - **Keywords:** 4–6 keywords immediately following the abstract (`\begin{keyword}...\end{keyword}` with `\sep`).
  - **Highlights:** Mandatory at submission (3–5 bullet points, ≤ 85 characters including spaces per bullet, uploaded as a separate file in Editorial Manager; draft highlights in `report/L11/submission/CHECKLIST.md`).
- **LaTeX template / class:** `elsarticle.cls` (`\documentclass[preprint,12pt]{elsarticle}` for review/submission; `[final,5p,times,twocolumn]` for published-length estimate). Initial submission supports "Your Paper Your Way"; revision/acceptance requires `elsarticle`.
- **Figure and bibliography rules:** Vector figures (TikZ/pgfplots embedded here, referencing `../figures/*.csv`) or high-resolution EPS/PDF/TIFF; numbered Elsevier bibliography style (`\bibliographystyle{elsarticle-num}`, referencing `../references.bib`).
- **Preprints / prior publication policy:** Elsevier permits sharing of electronic preprints anywhere at any time (including public repositories) and does not treat an electronic preprint or repository technical report as prior publication; upon publication, the preprint should be updated with the DOI.
- **Generative-AI policy:** Generative AI tools cannot be listed as authors. Substantive use in manuscript preparation must be disclosed in a dedicated section (*Declaration of generative AI and AI-assisted technologies in the manuscript preparation process*) placed immediately before the references; human authors must review, edit, and assume full responsibility for the content.
- **Open-access route and mandatory fees:** Hybrid journal. The traditional **subscription route carries no submission charge and no mandatory publication fee (no APC)**. Optional Gold Open Access carries an APC (list price ~USD 3,180 excluding taxes; `[HUMAN: confirm current APC / institutional agreement if OA is ever chosen]`).
- **Aims & scope fit (3 sentences):** *Statistics & Probability Letters* publishes concise, rapidly disseminated theoretical and methodological letters across statistics and probability. L11 proves an explicit varying-family collapse theorem ($\inf r = 0$) for the pairwise Bhattacharyya mutual-information surrogate under skewed priors, contrasts it with a positive fixed-family limit, and establishes a general prior-dependent allocation floor and computable Gaussian ratio certificates—all fitting within 5 published pages (`[final,5p,times,twocolumn]` ≤ 6-page limit). The concise theorem–proof–illustration structure matches SPL's scope and format.
- **Overlap with L18 flagship (`paper/`):** The flagship manuscript `paper/` summarizes L11's skewed-prior surrogate collapse and small-$N$ certification as an application/case study; this archived revision provides the self-contained Letter proof and numerical summary.
- **Compliance notes (no edits made to byte-identical E1′ text):**
  1. Length: **PASS** (5 published pages in `[final,5p,times,twocolumn]` ≤ 6-page limit).
  2. Abstract: **PASS** (182 words, single unsectioned paragraph).
  3. Keywords: **PASS** (5 keywords).
  4. AI declaration placement: **PASS** (immediately before `\bibliographystyle` / `\bibliography`, with `[HUMAN: ...]` placeholders).
  5. Minor non-blocking items flagged for the Architect: the stale pre-archive `papers/L11/` paths were updated to `report/L11/` in Amendment A1 (#2694); `main.tex` uses `cleveref` with a shared `theorem` counter (renders cleanly under local MiKTeX pdfTeX 1.40.27, but flagged in case CI TeX Live pdfTeX 1.40.28 ever builds it).

---

## 2. Basis and Evidence Cut-Off

- **Base `main` SHA:** `af91487789e057f4ed0f02153f0c29cac2dd758d`
- **Revised source blob (byte-identical, unedited):**
  - Source commit/path: `4582047917dea1f670e0695d7a04fad2b839ae18:papers/L11/submission/main.tex` (Architect E1′+A3 rewrite from superseded PR #2658, branch `editorial/2621-l11-e1-prime`)
  - SHA-256: `1163f4b1ca1620dbf88290b88f8c2a72844477a05c62129cf03d1b9dc22fab90` (271 lines)
- **Pre-E1′ archived submission basis:**
  - `report/L11/submission/main.tex` (git blob `a976e427821881cf66726e2ede0fc0326c539bc6`, 257 lines)
- **Shared assets referenced via relative paths (originals byte-identical):**
  - `report/L11/references.bib` (`../references`)
  - `report/L11/figures/fig1_bound.csv`, `report/L11/figures/fig1_quad.csv`, `report/L11/figures/fig1_finite_p.csv` (`../figures/*.csv`)
- **Evidence cut-off:** Repository evidence cutoff `f50c806d`, M6 revision `299461cb`; `docs/P16_GATE.md` (§§290, 292, 296, 298, 305, 326, 328–331); `reports/s-rq2-nonuniform/summary.md`; `reports/s-rq2-small-n-cert6/summary.md`.

---

## 3. Build, Pairing, and Measured Length

- **Build command (run in `report/L11/revised/`):**
  ```powershell
  pdflatex -interaction=nonstopmode main.tex
  bibtex main
  pdflatex -interaction=nonstopmode main.tex
  pdflatex -interaction=nonstopmode main.tex
  ```
  *(Note: `latexmk` was unavailable on this Windows host due to missing `perl`; three-pass `pdflatex` + `bibtex` produced a fully converged build with 0 undefined/multiply-defined references or citations.)*
- **TeX engine version:** `MiKTeX-pdfTeX 4.21 (MiKTeX 25.4)` / `MiKTeX pdfTeX-1.40.27`
- **File hashes and pairing:**
  - `report/L11/revised/main.tex` SHA-256: `78afa7d1d7bb65cc6c6b1ba1ef5478c8a44767b584fbb4ee6a0f507ac71341b4` (28,250 bytes, 271 lines; post-A1)
  - `report/L11/revised/main.pdf` SHA-256: `b42937c8a012ed7308fe61ed3a065f9d86e139dbb6265e2f1c4b4c47ea5de255` (458,610 bytes; post-A1)
- **Build diagnostics:**
  - Preprint page count (`[preprint,12pt]`): **11 pages**
  - Published-length estimate (`[final,5p,times,twocolumn]`, built in scratch outside repo): **5 pages** (≤ 6-page SPL limit)
  - Undefined / multiply-defined references or citations: **0**
  - `??` in `pdftotext`: **0**
  - Overfull `\hbox` (> 5 pt): **0** (total overfull `\hbox`: **0**)

---

## 4. Change List by Section (`report/L11/submission/main.tex` → `report/L11/revised/main.tex`)

- **Preamble & Title:** Added `cleveref` (`capitalise,nameinlink`), shared `theorem` numbering across `lemma`, `proposition`, `assumption`, `remark`; added `\TV` macro; retitled to *"Achieved Information Ratios of the Bhattacharyya Design Surrogate under Skewed Priors"*.
- **Abstract:** Tightened to 182 words; added exact rational/log expression $(\tfrac{1}{200}-1+\log 200)/(49-\log 50) \approx 0.0954427$ alongside the decimal.
- **§1 Introduction (`sec:intro`):** Concise problem framing and two-part roadmap; preserves all non-claims (`kolchinsky2017estimating`, `sason2016fdivergence`).
- **§2 Setting (`sec:setting`):** Moved non-assumptions to standalone sentences immediately after Assumptions 1 and 2; added explicit symmetry/monotonicity properties of $\gamma(\lambda)$.
- **§3 Varying-family collapse and fixed-family limits (`sec:collapse`):** Split the former 3-part `thm:impossibility` into `lem:kl-id` (Lemma 3), `thm:impossibility` (Theorem 4), and `prop:fixed` (Proposition 5), each with a **complete self-contained proof** (replacing the former proof sketch; adds explicit numerical check $\approx 1.017$ at $\nu=8$ in Step 3 of Theorem 4). Retained Figure 1 (`fig:surrogate-failure`) and Remark 6 (`rem:fixed`).
- **§4 A prior-dependent floor and computable certificates (`sec:bounds`):** Added **complete self-contained proofs** for `prop:nonuniform` (Proposition 7, with $\chi^2$ bound pointer to Appendix B) and `thm:cert` (Theorem 9, all parts (a)–(d)); renamed tail bound $T(R) \to \varepsilon_{\mathrm{tail}}(R)$ to avoid clashing with target $T \in \mathcal{T}$.
- **§5 Numerical evidence (`sec:emp`):** Tightened prose; folded the crossing-safe quadrature remark (`rem:crossing`) into the final paragraph of §5 without dropping any number or qualification.
- **§6 Related work and limitations (`sec:rel-lim`):** Tightened prose; preserved all 11 citations, all limitations, Data & Code Availability (with explicit `docs/P16_GATE.md` section pointers), and the Generative-AI declaration placeholder.
- **A1:** archived paths `papers/L11/` → `report/L11/` (4 occurrences: 1 prose pointer, 3 `% src:` comments); Architect amendment, #2694.

---

## 5. Open `[HUMAN: ...]` Items

- `[HUMAN: author names, author order, and corresponding author]`
- `[HUMAN: institutional affiliations and addresses]`
- `[HUMAN: CRediT authorship contribution statement]`
- `[HUMAN: funding and competing interests declarations]`
- `[HUMAN: confirm AI model versions, human review, editing, and full responsibility in the Generative-AI declaration]`
- `[HUMAN: separate Highlights file (3–5 bullets, ≤ 85 chars each) for Editorial Manager]`
- `[HUMAN: licence choice, subscription vs. Gold OA route, and any APC/institutional agreement verification]`
- `[HUMAN: promotion from archived/M6 to M7, arXiv posting, and formal submission]`
