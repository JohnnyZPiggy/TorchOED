# Provenance and Journal-Fit Audit — L13 (`report/L13/revised/`)

**Provisional profile:** *Statistics & Probability Letters* (Elsevier; Letter / short communication). This is an internal editorial revision inside the repository, **not** a submission, venue commitment, M7 promotion, authorship decision, arXiv posting, or editor contact.

---

## 1. Step 1 — Journal-Fit Audit (checked 2027-01-02 UTC)

- **Journal:** *Statistics & Probability Letters* (SPL; Elsevier, ScienceDirect).
- **Official URLs:**
  - Journal homepage / Aims & Scope: https://www.sciencedirect.com/journal/statistics-and-probability-letters
  - Guide for Authors: https://www.sciencedirect.com/journal/statistics-and-probability-letters/publish/guide-for-authors
  - Elsevier LaTeX instructions: https://www.elsevier.com/latex
  - Elsevier Generative AI Policy for Journals: https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals
  - Elsevier Article Sharing / Preprint Policy: https://www.elsevier.com/about/policies-and-standards/sharing
- **Date checked:** 2027-01-02 UTC.
- **Article type:** Letter / short communication.
- **Length limit:** Strictly **≤ 6 published journal pages** (approximately 13 double-spaced typed pages), including title, abstract, text, tables, figures, and references.
- **Abstract / Highlights / Keywords rules:**
  - **Abstract:** Concise single unsectioned paragraph (150–250 words; measured in `revised/main.tex`: 174 words).
  - **Keywords:** Up to 6 keywords immediately following the abstract (`\begin{keyword}...\end{keyword}` with `\sep`; 6 included).
  - **Highlights:** Mandatory at submission (3–5 bullet points, ≤ 85 characters including spaces per bullet, uploaded as a separate editable file in Editorial Manager; 4 draft bullets ≤ 79 chars already drafted in `report/L13/submission/CHECKLIST.md`).
- **LaTeX template / class:** `elsarticle.cls` (`\documentclass[preprint,12pt]{elsarticle}` for submission; `[final,5p,times,twocolumn]` used for published-length estimate).
- **Figure and bibliography rules:** No figures (1 table); numbered Elsevier bibliography style (`\bibliographystyle{elsarticle-num}`, pointing unchanged to `../references.bib`, 14 cited entries of 19 in `../references.bib`).
- **Preprint / prior publication policy:** Elsevier permits sharing electronic preprints on non-commercial preprint servers and public institutional/code repositories prior to submission and does not treat an electronic preprint or repository technical report as prior publication; the archived report in this public repository must be disclosed at submission (`[HUMAN: confirm disclosure wording]`).
- **Generative-AI policy:** AI tools cannot be listed as authors; substantive use in manuscript preparation must be disclosed in a dedicated section (*Declaration of generative AI and AI-assisted technologies in the manuscript preparation process*) placed immediately before the references; human authors must review, edit, and take full responsibility. Placeholder declaration kept without attesting human review.
- **Open-access route and mandatory fees:** Hybrid journal supporting traditional subscription publishing with **no mandatory APC** (optional Gold Open Access carries an APC; `[HUMAN: confirm current route/APC and institutional agreement]`).
- **Aims & scope fit:** *Statistics & Probability Letters* publishes concise theoretical and methodological letters across statistics and probability. This Letter proves that finite-budget total-effect Bayes risk $-R(n)$ on a known linear-Gaussian SCM is neither submodular nor supermodular (on two different models, Theorem 1) and derives an exact-moment nodewise genie lower bound $B(n) \le R(n)$ with a certified rotated-cone convex simplex program $B^*(N) \le \min R(n)$ (Theorems 2–3 and Proposition 1). Its self-contained theorem–proof–illustration format fits SPL at 5 estimated published pages (≤ 6-page limit).
- **Unresolved terms:** `[HUMAN: author names/affiliations, CRediT, funding, competing interests, separate Highlights file, cover letter, AI-declaration confirmation, licence/OA route, M7/submission decision]`.

---

## 2. Basis and Evidence Cut-Off

- **Base `main` SHA:** `bd8f6219575111f5a4fc306f8b6459ea1de6d7e6`
- **Basis files (all originals in `report/L13/` kept byte-identical):**
  - `report/L13/submission/main.tex` — git blob `6e46f6d01f4d2bcfceb139456e4f445b033623fe`
  - `report/L13/main.tex` — git blob `9bf2afafa2bbe7419db76c3fe43f3fe5e07ba68a`
  - `report/L13/references.bib` — git blob `a5c0549aa1e80354b185fe95fdcfd7fdb87e4b8e`
  - `report/L13/AUDIT.md` — git blob `a75dc45254b036c04ef2e730cca050a3244a739b`
  - `report/L13/REVIEW_RESPONSE.md` — git blob `518ce92a5c774538f7cc08a4147f1339a2112b3e`
  - `report/L13/submission/CHECKLIST.md` — git blob `ff0011abce3c6d540d87c703ac5afed778597381`
  - `report/L13/submission/REPRODUCIBILITY.md` — git blob `9733f70dc36b0fc2bc45ea0007abd559bf839186`
  - `report/L13/submission/HUMAN_GATE.md` — git blob `6b227796ff8f2d4ddf0b4d14ecda8f918d0d1d1f`
- **Evidence cut-off:** M6 revision `e245fdfb` (registry `3c7bb616`); `docs/P16_GATE.md` §279 (PR `#1966`), §280 (PR `#1979`, §280(h) clarification `1240b08`), §282 (PR `#1997`); `src/torchoed/causal.py`; `tests/test_causal_unknown_noise_279.py`, `tests/test_causal_bayes_risk_280.py`, `tests/test_causal_risk_bound_282.py`; `reports/p16-effect-workflow/` (PR `#1967`).

---

## 3. Build, Pairing, and Digests

- **Build command (in `report/L13/revised/`):** `pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex` (MiKTeX `latexmk.exe` requires Perl, absent on the Windows host; 3-pass `pdflatex` + `bibtex` produces the exact paired PDF).
- **Engine version:** `MiKTeX-pdfTeX 4.21 (MiKTeX 25.4)`.
- **Build diagnostics:** 0 undefined or multiply-defined references/citations, 0 `??` in `pdftotext`, 0 overfull `\hbox` (0 > 5 pt).
- **Page counts:**
  - Committed preprint build (`[preprint,12pt]`): **11 pages**.
  - Measured published-length estimate (`[final,5p,times,twocolumn]` test build outside repo): **5 pages** (≤ 6-page SPL limit).
- **File digests (exact paired build from committed `main.tex`):**
  - `report/L13/revised/main.tex`: `b918633b765319c10225eed0db13b3482b05ef0e162bc848f177ad7f8856471e` (24,657 bytes)
  - `report/L13/revised/main.pdf`: `e64f48e1da4b28c92f8c6361b8fc279a23ceaa8b60d1af73142dd15786b387df` (428,268 bytes, 11 pages)

---

## 4. Change List by Section (relative to `report/L13/submission/main.tex`)

- **Abstract:** Preserved every mathematical claim, exact-vs-numerical qualification, and scope boundary (174 words); replaced "supplementary technical version" with "archived technical report".
- **§1 Introduction (`sec:intro`):** Removed decorative bold (`\textbf{known-noise}`) and decorative `\emph{not}`; added one sentence stating the exact overlap with Section 7.4 of the companion L18 framework manuscript (`paper/main.tex`, which covers only the three-stage delta-method surrogate workflow, its contrast with exact Bayes risk, and the 1000-replicate CPU workflow benchmark, whereas the structural counterexamples and genie convex lower bound are specific to this Letter) and pointing to `report/L13/main.tex`.
- **§2 Setting and Bayes-Risk Structure (`sec:structure`):** Promoted the inline DAG/SCM/prior/intervention setup into titled Assumption 1 (`assump:scm`, items `(a)`–`(c)`) with every symbol defined before use and a standalone non-assumptions sentence; stated Definition 1 (`def:risk`) and Theorem 1 (`thm:structure`) under Assumption 1; structured the proof of Theorem 1 into labelled Steps 1–3; added Remark 1 (`rem:structure-scope`) stating non-claims with one-line reasons (two different graphs, no submodularity-ratio claim, known-noise scope); replaced `papers/L13/main.tex` → `report/L13/main.tex`.
- **§3 Genie Lower Bound and Certified Simplex Allocation (`sec:genie`):** Stated Theorems 2–3 (`thm:genie`, `thm:convex`) and Proposition 1 (`prop:moments`) under Assumption 1 with `:=` definitions and explicit domains; resolved three-way symbol clash on $v$ in Proposition 1 (edge-exponent vector $v \to \alpha$, parent index $v \to u'$, keeping $v_s$ for innovation variance) and epigraph variable clash $t \to \zeta$ in Theorem 3 proof; replaced all occurrences of `"for any"` with `"for every"`; moved scope/non-claim qualifications into Remark 2 (`rem:genie-scope`) alongside the van Trees / Bayesian Cramér–Rao comparison (`gill1995applications`).
- **§4 Numerical Illustration and Scope (`sec:numerics`):** Replaced `papers/L13/main.tex` → `report/L13/main.tex` and `HUMAN_GATE.md` → `report/L13/submission/HUMAN_GATE.md`; marked exact vs. Monte Carlo vs. float64 quantities explicitly in prose and Table 1; removed trailing period from `\paragraph{Related work and limitations}`; added Elsevier placeholder paragraphs (`CRediT authorship contribution statement`, `Declaration of competing interest`, `Funding`) and `Data and code availability` with exact PR/SHA provenance pointers. Every number preserved verbatim.

---

## 5. Open `[HUMAN: ...]` Items

- `[HUMAN: author names, author order, corresponding author, and institutional affiliations]`
- `[HUMAN: CRediT authorship contribution statement]`
- `[HUMAN: funding and competing interests declarations]`
- `[HUMAN: separate Highlights file (3–5 bullets, ≤ 85 chars each; 4 drafts in report/L13/submission/CHECKLIST.md) and cover letter]`
- `[HUMAN: confirm AI model versions, human review, editing, and full responsibility in the Generative-AI declaration]`
- `[HUMAN: licence choice, subscription vs. Gold OA route, and any APC/institutional agreement verification]`
- `[HUMAN: promotion from archived/M6 to M7, arXiv posting, and formal submission]`
