# Provenance and Journal-Fit Audit — L01 (`report/L01/revised/`)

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
  - Abstract: concise standalone paragraph (≤ 250 words; measured in `revised/main.tex`: 184 words).
  - Highlights: mandatory, uploaded as a separate editable text file (3–5 bullet points; Elsevier standard cap ≤ 85 characters including spaces per bullet; note `submission/CHECKLIST.md` drafted 4 bullets at ≤ 125 chars, so `[HUMAN: tighten Highlights bullets to ≤ 85 chars before any submission]`).
  - Keywords: 3–6 keywords (5 included).
  - Cover letter: mandatory at submission to state novelty and contribution beyond existing literature (`[HUMAN: finalize before any submission]`).
- **LaTeX template / class:** `elsarticle` (`\documentclass[preprint,12pt]{elsarticle}` for submission; `[final,5p,times,twocolumn]` used for published-page estimate).
- **Figure and bibliography rules:** No figures; numerical bibliography (`\bibliographystyle{elsarticle-num}`, pointing unchanged to `../references.bib`, 11 cited entries (of 15 in `../references.bib`)).
- **Preprint / prior publication policy:** Elsevier permits posting on non-commercial preprint servers and institutional/code repositories prior to submission; the archived report in this public repository must be disclosed at submission (`[HUMAN: confirm disclosure wording]`).
- **Generative-AI policy:** AI tools cannot be listed as authors; substantive use in manuscript preparation must be disclosed in a dedicated section before references; human authors must review, edit, and take full responsibility. Placeholder declaration kept without attesting human review.
- **Open-access route and mandatory fees:** Hybrid journal supporting traditional subscription publishing with **no mandatory APC** (optional Gold Open Access carries an APC; `[HUMAN: verify current route/APC and institutional agreement]`).
- **Aims & scope fit:** *Operations Research Letters* publishes concise, rigorously grounded methodological papers across operations research and optimization. This short methodological paper establishes an exact-arithmetic finite-gap support and uniqueness certificate for finite-candidate D-optimal designs via Lambert-$W$ enclosures and a rank-one basis margin (Theorem 1), together with an explicit $C^1$ counterexample showing non-existence of directional derivatives of $M^*(t)$ at degenerate optima (Proposition 1). Its concise theorem–proof–illustration structure fits ORL's format at 4 estimated published pages (≤ 8-page limit).
- **Unresolved terms:** `[HUMAN: author names/affiliations, CRediT, funding, competing interests, Highlights file (≤ 85 chars/bullet), cover letter, verification of 4 paywalled references, AI-declaration confirmation, licence/OA route, M7/submission decision]`.

---

## 2. Basis and Evidence Cut-Off

- **Base `main` SHA:** `ad8a5f100c0876ecb1c8c65550c4bb3843a0715e`
- **Basis files (all originals in `report/L01/` kept byte-identical):**
  - `report/L01/submission/main.tex` — git blob `e6b44a5457867a443253921c1705ac7c8ae1fe08`
  - `report/L01/main.tex` — git blob `964a010f2bf8a8bbd1ee2d760f68ead0314fcbfa`
  - `report/L01/references.bib` — git blob `21b94a0df932f3b8fa7ec05a3ba1017edce5d403`
  - `report/L01/AUDIT.md` — git blob `36155f5c9dc5fa4eb18982b6205e5c209b58d242`
  - `report/L01/REVIEW_RESPONSE.md` — git blob `7786d7bb1f82a188fbf26408622308a34b9edb57`
  - `report/L01/submission/CHECKLIST.md` — git blob `938ac5c204e7164ba1fd32944a082029654212ff`
  - `report/L01/submission/REPRODUCIBILITY.md` — git blob `e12420dc42f34f7e18e8f964a6a0ec5904420421`
  - `report/L01/submission/HUMAN_GATE.md` — git blob `9205bde111784590889e442d0fce365ddae8a599`
- **Evidence cut-off:** M6 revision `c0766b50` (registry `3c7bb616`); `src/torchoed/solvers/differentiable.py` (line 56 verified unchanged at `ad8a5f10`); `docs/P12_GATE.md` §248, §275, §278 (PRs `#1731`, `#1928`, `#1957`; M6 revision and §248(e) erratum PR `#2431`); `tests/test_d_optimal_layer_248.py`, `tests/test_d_layer_degenerate_275.py`, `tests/test_d_directional_278.py`; `reports/p12-layer-demo/`, `reports/p12-unrolled-vs-implicit/`.

---

## 3. Build, Pairing, and Digests

- **Build command (in `report/L01/revised/`):** `pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex` (MiKTeX `latexmk.exe` requires Perl, which is not installed on the Windows host; 3-pass `pdflatex` + `bibtex` produces the exact paired PDF).
- **Engine version:** `MiKTeX-pdfTeX 4.21 (MiKTeX 25.4)`.
- **Build diagnostics:** 0 undefined or multiply-defined references/citations, 0 `??` in `pdftotext`, 0 overfull `\hbox` > 5 pt.
- **Page counts:**
  - Committed preprint build (`[preprint,12pt]`): **9 pages**.
  - Measured published-length estimate (`[final,5p,times,twocolumn]` test build outside repo): **4 pages** (≤ 8-page ORL limit).
- **File digests (exact paired build from committed `main.tex`):**
  - `report/L01/revised/main.tex`: `2c73cce68f403b4d25b8383e816be18076966e6efa1d5d31c5328e98385fba38` (22,137 bytes)
  - `report/L01/revised/main.pdf`: `087bb8d805a926cf6127177fb8c042d373aaa49a3780121ebe450cedae33afff` (420,792 bytes, 9 pages)

---

## 4. Change List by Section (relative to `report/L01/submission/main.tex`)

- **Abstract:** Preserved every mathematical claim, scope qualification, and exact-arithmetic vs. float64 distinction; minor phrasing tightening.
- **§1 Introduction (`sec:intro`):** Replaced `papers/L01/main.tex` → `report/L01/main.tex`; added one sentence noting overlap with Section 5 of the companion L18 framework manuscript (`paper/main.tex`: regimes (ii)–(iii) and the finite-gap support test); removed decorative `\emph{and uniqueness}`.
- **§2 Setting and Computable Support Certificate (`sec:cert`):** Defined $\Sym(p)$ and $\vecsym$ before use; added titled Assumption 1 (`assump:setting`) with items `(a)`–`(c)` and a standalone non-assumptions sentence; stated Theorem 1 (`thm:cert`) under Assumption 1 with `:=` definitions and explicit quantifier domains; structured the proof into labelled Step 1 (Part (a)) and Step 2 (Part (b)) with `"for all"` / `"for every"` (replacing `"for any"`); expanded Remark 1 (`rem:full-col-rank`) to include the exact-arithmetic vs. float64 and Pronzato/Harman–Pronzato non-claims.
- **§3 Non-Differentiability of $M^*(t)$ in a $C^1$ Family (`sec:counterexample`):** Stated Proposition 1 (`prop:counterexample`) explicitly in exact arithmetic with `:=` definitions; renamed the proof variable $a = 1 + h(t) \to u(t) := 1 + h(t)$ to eliminate the symbol clash with Lambert-$W$ root $a$ from Theorem 1; structured the proof into labelled Steps 1–3; added Remark 2 (`rem:counterexample-scope`) stating what Proposition 1 does not claim.
- **§4 Relation to Classical Sensitivity and Numerical Illustration (`sec:classical`):** Replaced `papers/L01/main.tex` → `report/L01/main.tex`; marked the numerical illustration and Table 1 caption explicitly as float64; removed trailing periods from `elsarticle` `\paragraph` titles (preventing `..`); added Elsevier placeholder paragraphs (`CRediT authorship contribution statement`, `Declaration of competing interest`, `Funding`) and `Data and code availability` with `\path{...}` provenance pointers; updated `HUMAN_GATE.md` path in the Generative-AI placeholder to `report/L01/submission/HUMAN_GATE.md`. Every number preserved verbatim.

---

## 5. Open `[HUMAN: ...]` Items

- `[HUMAN: author names, author order, corresponding author, and institutional affiliations]`
- `[HUMAN: CRediT authorship contribution statement]`
- `[HUMAN: funding and competing interests declarations]`
- `[HUMAN: separate Highlights file (3–5 bullets, ≤ 85 chars each) and cover letter for Editorial Manager]`
- `[HUMAN: independently verify the 4 paywalled classical references (robinson1980strongly, jittorntrum1984solution, shapiro1988perturbation, bonnans2000perturbation) if theorem/page citations are desired]`
- `[HUMAN: confirm AI model versions, human review, editing, and full responsibility in the Generative-AI declaration]`
- `[HUMAN: licence choice, subscription vs. Gold OA route, and any APC/institutional agreement verification]`
- `[HUMAN: promotion from archived/M6 to M7, arXiv posting, and formal submission]`
