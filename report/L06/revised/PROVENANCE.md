# Provenance and Journal-Fit Audit — L06 (`report/L06/revised/`)

**Provisional profile:** *Operations Research Letters* (Elsevier; short methodological paper). This is an internal editorial revision inside the repository, **not** a submission, venue commitment, M7 promotion, authorship decision, arXiv posting, or editor contact.

---

## 1. Step 1 — Journal-Fit Audit (checked 2027-01-02 UTC)

- **Journal:** *Operations Research Letters* (ORL; Elsevier, ScienceDirect).
- **Official URLs:**
  - Journal homepage / Aims & Scope: https://www.sciencedirect.com/journal/operations-research-letters
  - Guide for Authors: https://www.sciencedirect.com/journal/operations-research-letters/publish/guide-for-authors
  - Open Access Options: https://www.sciencedirect.com/journal/operations-research-letters/publish/open-access-options
  - Elsevier LaTeX instructions: https://www.elsevier.com/latex
  - Elsevier Generative AI Policy for Journals: https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals
  - Elsevier Article Sharing / Preprint Policy: https://www.elsevier.com/about/policies-and-standards/sharing
- **Date checked:** 2027-01-02 UTC.
- **Article type:** Short methodological paper.
- **Length limit:** Strictly **≤ 8 published journal pages** (including title, abstract, text, tables, and references); extended proofs or supplementary material may be placed in an online appendix.
- **Abstract / Highlights / Keywords rules:**
  - **Abstract:** Concise standalone paragraph (≤ 250 words; measured in `revised/main.tex`: 207 words).
  - **Keywords:** 3–6 keywords (5 included).
  - **Highlights:** Mandatory, uploaded as a separate editable file (3–5 bullet points, ≤ 85 characters including spaces per bullet; 4 drafts ≤ 81 chars already in `report/L06/submission-orl/CHECKLIST.md`).
  - **Cover letter:** Mandatory at submission (`[HUMAN: finalize before any submission]`).
- **LaTeX template / class:** `elsarticle.cls` (`\documentclass[preprint,12pt]{elsarticle}` for submission; `[final,5p,times,twocolumn]` used for published-length estimate).
- **Figure and bibliography rules:** No figures (1 table); numerical bibliography (`\bibliographystyle{elsarticle-num}`, pointing unchanged to `../references.bib`, 16 cited entries of 16 in `../references.bib`).
- **Preprint / prior publication policy:** Elsevier permits posting on non-commercial preprint servers and institutional/code repositories prior to submission; the archived report in this public repository must be disclosed at submission (`[HUMAN: confirm disclosure wording]`).
- **Generative-AI policy:** AI tools cannot be listed as authors; substantive use in manuscript preparation must be disclosed in a dedicated section immediately before the references; human authors must review, edit, and take full responsibility. Placeholder declaration kept without attesting human review.
- **Open-access route and mandatory fees:** Hybrid journal supporting traditional subscription publishing with **no mandatory APC** (optional Gold Open Access carries an APC; `[HUMAN: confirm current route/APC and institutional agreement]`).
- **Aims & scope fit:** *Operations Research Letters* publishes concise, rigorously grounded methodological papers across operations research and optimization. This paper establishes an explicit, all-candidate, real-arithmetic tangent-dual box lower bound $L_{A2}(w,B)$ for standardized maximin A-optimal design over a continuous parameter box (Theorem 1), contrasts it with a fixed-dual $O(R)$ loss counterexample (Example 1), proves local $-O(R^2)$ envelope cancellation at a regular exact centre optimum (Theorem 2), and provides an optional $C^3$ cubic-remainder refinement $L_{A3}$ (Theorem 3). It fits ORL's format at 6 estimated published pages (≤ 8-page limit), consistent with the `FIT` assessment in `report/L06/README.md`.
- **Unresolved terms:** `[HUMAN: author names/affiliations, CRediT, funding, competing interests, separate Highlights file, cover letter, AI-declaration confirmation, licence/OA route, M7/submission decision]`.

---

## 2. Basis and Evidence Cut-Off

- **Base `main` SHA:** `bd8f6219575111f5a4fc306f8b6459ea1de6d7e6`
- **Basis files (all originals in `report/L06/` kept byte-identical):**
  - `report/L06/submission-orl/main.tex` — git blob `490297eb62a345548fcdf76316930801173e6cad`
  - `report/L06/main.tex` — git blob `f7efb5d55f612989d2754b32aa22cce43f57582d`
  - `report/L06/references.bib` — git blob `840f67cf6c2eed42bcbd46140f84a4919f6417c3`
  - `report/L06/AUDIT.md` — git blob `304fb2619c5fd6bdee7f727bc64eb7531d6a4000`
  - `report/L06/REVIEW_RESPONSE.md` — git blob `b540c627b35f9213b928b34bb7b8583bdc008e96`
  - `report/L06/submission-orl/CHECKLIST.md` — git blob `b5f4449687c7f2314951b32537734378b98cec31`
  - `report/L06/submission-orl/REPRODUCIBILITY.md` — git blob `311b5e39ff12b87a3637080bdb6cdc32e27ca7e7`
  - `report/L06/submission-orl/HUMAN_GATE.md` — git blob `1b235ae34d04975b84a25a675040c894e47e9afa`
- **Evidence cut-off:** Frozen evidence `6802bfe8` (M5 clarification PR `#2464` `2e067d46`; M6 review PR `#2555` `2f679239`); `docs/P9_GATE.md` §215 (PR `#1513`), §285 (PR `#2042`, report PR `#2045`), §289 (PR `#2044`, wiring PR `#2079`), §313 (PR `#2189`, wiring PR `#2201`); `src/torchoed/certificates/robust.py` (lines 1278–1299, 1527–1585), `src/torchoed/solvers/maximin.py`; `tests/test_box_a_bound_285.py`, `tests/test_box_a_bound_289.py`, `tests/test_box_a_bound_313.py`; `reports/p9-box-a-285/summary.md`.

---

## 3. Build, Pairing, and Digests

- **Build command (in `report/L06/revised/`):** `pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex` (MiKTeX `latexmk.exe` requires Perl, absent on the Windows host; 3-pass `pdflatex` + `bibtex` produces the exact paired PDF).
- **Engine version:** `MiKTeX-pdfTeX 4.21 (MiKTeX 25.4)`.
- **Build diagnostics:** 0 undefined or multiply-defined references/citations, 0 `??` in `pdftotext`, 0 overfull `\hbox` (0 > 5 pt).
- **Page counts:**
  - Committed preprint build (`[preprint,12pt]`): **15 pages**.
  - Measured published-length estimate (`[final,5p,times,twocolumn]` test build outside repo): **6 pages** (≤ 8-page ORL limit).
- **File digests (exact paired build from committed `main.tex`):**
  - `report/L06/revised/main.tex`: `236630182a469b04403192fd6168e0493522cbddddf8ece6f7bf3a57a2cd076c` (38,242 bytes)
  - `report/L06/revised/main.pdf`: `3e3c49dbb8218ebf11177316cacec3b9fe1e389c2f111e8aaaed24c2b75d6a6d` (493,658 bytes, 15 pages)

---

## 4. Change List by Section (relative to `report/L06/submission-orl/main.tex`)

- **Abstract:** Removed internal gate tags (`§289`, `§215`, `§285`, `§313`, `PROVED`, `CONDITIONAL`) while preserving every mathematical claim, exact-vs-float64 qualification, and scope caveat (207 words).
- **§1 Introduction (`sec:intro`):** Replaced `papers/L06/` → `report/L06/`; removed internal gate tags; added one sentence stating the exact overlap with Sections 4.5 and 7.1 of the companion L18 framework manuscript (`paper/main.tex`: continuum parameter-box bracket `lower <= \varrho^*_\Theta <= upper` of `box_maximin_design` on six D-optimal Michaelis--Menten and exponential-decay intervals, whereas L06 proves the standardized A-optimal tangent-dual bound $L_{A2}$, $O(R)$ counterexample, local $-O(R^2)$ cancellation, and optional $C^3$ refinement $L_{A3}$).
- **§2 Setting (`sec:setting`):** Promoted the inline box/feature/A-loss setup into titled Assumption 1 (`assump:box`, items `(a)`–`(c)`) with every symbol defined before use and a standalone non-assumptions sentence; replaced `"for any"` with `"for every"` in Lemma 1 (`lem:duality`) and its proof.
- **§3 Fixed-Dual Baselines (`sec:baseline`):** Stated Propositions 1–2 (`prop:num`, `prop:fixedz`) under Assumption 1 with `:=` definitions, `"for every"`, and multi-line aligned displays (eliminating overfull boxes); kept Example 1 (`ex:diag`) verbatim in mathematical content.
- **§4 Tangent-Dual Box Bound (`sec:main`):** Stated Definition 1 (`def:tangent`) and Theorems 1–2 (`thm:bound`, `thm:order`) under Assumption 1 with `:=` definitions, multi-line aligned display for $L_{A2}$, and labelled proof Steps 1–5 (replacing internal `papers/L06/AUDIT.md §5` pointer); replaced `"for any"` with `"for every"` in Remark 1 (`rem:proxy`).
- **§5 Optional Cubic-Remainder Refinement (`sec:cubic`):** Retitled section to remove internal `\S313` tag; stated Theorem 3 (`thm:cubic`) under Assumption 1 and the setting of Theorem 1 (`thm:bound`: $Z_0 \succ 0$ SPD, $Z_1,\dots,Z_d$ symmetric, Hessian bounds $H_i \ge \sup_B \|\nabla^2 f_i\|$) with `:=` definitions.
- **§6 Numerical Illustration (`sec:num`):** Replaced `papers/L06/` → `report/L06/`; preserved every exact rational diagonal value, every float64 Michaelis--Menten observation, Table 1 (wrapped in `\resizebox` to eliminate overfull), §285 report numbers (5/5 vs 4/5 boxes, slope 1.055), and PR-only caveat for #2079/#2201.
- **§7–§8 Limitations, Related Work, and End Matter:** Replaced `papers/L01/`, `papers/L06/`, `papers/L07/` → `report/L01/`, `report/L06/`, `report/L07/`; removed trailing periods from `\paragraph` headings; added Elsevier placeholder paragraphs (`CRediT authorship contribution statement`, `Declaration of competing interest`, `Funding`), expanded `Data and code availability` with exact PR descriptions, and standardized the Generative-AI declaration section before references.

---

## 5. Open `[HUMAN: ...]` Items

- `[HUMAN: author names, author order, corresponding author, and institutional affiliations]`
- `[HUMAN: CRediT authorship contribution statement]`
- `[HUMAN: funding and competing interests declarations]`
- `[HUMAN: separate Highlights file (3–5 bullets, ≤ 85 chars each; 4 drafts in report/L06/submission-orl/CHECKLIST.md) and cover letter]`
- `[HUMAN: confirm AI model versions, human review, editing, and full responsibility in the Generative-AI declaration]`
- `[HUMAN: licence choice, subscription vs. Gold OA route, and any APC/institutional agreement verification]`
- `[HUMAN: promotion from archived/M6 to M7, arXiv posting, and formal submission]`
