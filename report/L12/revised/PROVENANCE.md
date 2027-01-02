# Provenance and Journal-Fit Audit — L12 (`report/L12/revised/`)

**Provisional profile:** *Physics Letters A* (Elsevier; Letter / short communication). This is an internal editorial revision inside the repository, **not** a submission, venue commitment, M7 promotion, authorship decision, arXiv posting, or editor contact.

---

## 1. Step 1 — Journal-Fit Audit (checked 2027-01-02 UTC)

- **Journal:** *Physics Letters A* (PLA; Elsevier, ScienceDirect).
- **Official URLs:**
  - Journal homepage / Aims & Scope: https://www.sciencedirect.com/journal/physics-letters-a
  - Guide for Authors: https://www.sciencedirect.com/journal/physics-letters-a/publish/guide-for-authors
  - Open Access Options: https://www.sciencedirect.com/journal/physics-letters-a/publish/open-access-options
  - Elsevier LaTeX instructions: https://www.elsevier.com/latex
  - Elsevier Generative AI Policy for Journals: https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals
  - Elsevier Article Sharing / Preprint Policy: https://www.elsevier.com/about/policies-and-standards/sharing
- **Date checked:** 2027-01-02 UTC.
- **Article type:** Short communication / Letter (Original Research; "Your Paper Your Way" at initial submission).
- **Length limit:** No rigid publisher page cap stated in the current Guide for Authors (concise Letter communications typically ~2,000–6,000 words; project target ~5–7 published journal pages).
- **Abstract / Highlights / Keywords rules:**
  - **Abstract:** Concise single unsectioned paragraph (≤ 250 words; measured in `revised/main.tex`: 191 words).
  - **Keywords:** 4–6 keywords immediately following the abstract (`\begin{keyword}...\end{keyword}` with `\sep`; 6 included).
  - **Highlights:** Mandatory at submission (3–5 bullet points, ≤ 85 characters including spaces per bullet, uploaded as a separate editable file in Editorial Manager; 4 draft bullets ≤ 83 chars already drafted in `report/L12/submission/CHECKLIST.md`).
- **LaTeX template / class:** `elsarticle.cls` (`\documentclass[preprint,12pt]{elsarticle}` for submission; `[final,5p,times,twocolumn]` used for published-length estimate).
- **Figure and bibliography rules:** No figures (1 table); numbered Elsevier bibliography style (`\bibliographystyle{elsarticle-num}`, pointing unchanged to `../references.bib`, 19 cited entries of 19 in `../references.bib`).
- **Preprint / prior publication policy:** Elsevier permits sharing electronic preprints on non-commercial preprint servers and public institutional/code repositories prior to submission and does not treat an electronic preprint or repository technical report as prior publication; the archived report in this public repository must be disclosed at submission (`[HUMAN: confirm disclosure wording]`).
- **Generative-AI policy:** AI tools cannot be listed as authors; substantive use in manuscript preparation must be disclosed in a dedicated section (*Declaration of generative AI and AI-assisted technologies in the manuscript preparation process*) placed immediately before the references; human authors must review, edit, and take full responsibility. Placeholder declaration kept without attesting human review.
- **Open-access route and mandatory fees:** Hybrid journal supporting traditional subscription publishing with **no mandatory APC** (optional Gold Open Access carries an APC; `[HUMAN: confirm current route/APC and institutional agreement]`).
- **Aims & scope fit:** *Physics Letters A* publishes rapid, concise theoretical and methodological contributions in quantum information and mathematical physics. This Letter establishes an exact-arithmetic two-sided finite-shot Bayes-risk enclosure $L(n) \le R(n) \le U(n)$ and supporting-hyperplane integer-allocation excess-risk bound for fixed noisy two-outcome single-qubit POVMs under isotropic polynomial priors $\pi_\alpha$ ($\alpha > 1$), together with an $N=1$ counterexample ($8/25 < 26/81$) separating continuous relaxation from integer risk. Editorial risk noted in `report/L12/submission/CHECKLIST.md` and `HUMAN_GATE.md`: significance for PLA is a human-only venue judgment (`[HUMAN: confirm PLA vs. any fallback]`).
- **Unresolved terms:** `[HUMAN: author names/affiliations, CRediT, funding, competing interests, separate Highlights file, cover letter, venue significance judgment, AI-declaration confirmation, licence/OA route, M7/submission decision]`.

---

## 2. Basis and Evidence Cut-Off

- **Base `main` SHA:** `bd8f6219575111f5a4fc306f8b6459ea1de6d7e6`
- **Basis files (all originals in `report/L12/` kept byte-identical):**
  - `report/L12/submission/main.tex` — git blob `1317c2ac493e593474bf9d7fae7873fe0bcb8be9`
  - `report/L12/main.tex` — git blob `7a845e0cd25b6f23c66860a6f3a204b6a6ae70f3`
  - `report/L12/references.bib` — git blob `7903fe7b483546e811ff7e82c8ea370dd507dc4d`
  - `report/L12/AUDIT.md` — git blob `fd03432ba7c302e5013e090e7f4b5d928278d488`
  - `report/L12/REVIEW_RESPONSE.md` — git blob `c9202b389ca1a161c99afa0c225ec4ffeb2a51cb`
  - `report/L12/submission/CHECKLIST.md` — git blob `ac650e6447a2da1d48d7f618e1cbd75eac2f1ff0`
  - `report/L12/submission/REPRODUCIBILITY.md` — git blob `524b7533c850290396f5108d4786203f16fbc40d`
  - `report/L12/submission/HUMAN_GATE.md` — git blob `6e0536a5b8d48455bf97b3d8cb8492e3e2792e8e`
- **Evidence cut-off:** M6 revision and §274(g) clarification `f3dc1329` (registry `3c7bb616`); `docs/P17_GATE.md` §269 (PR `#1862`), §270 (PR `#1880`), §274 (PR `#1949`); `src/torchoed/quantum.py`; `tests/test_quantum_269.py`, `tests/test_quantum_robust_270.py`, `tests/test_quantum_finite_shots_274.py`; `reports/p17-noisy-allocation/`, `reports/p17-tomography/`.

---

## 3. Build, Pairing, and Digests

- **Build command (in `report/L12/revised/`):** `pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex` (MiKTeX `latexmk.exe` requires Perl, absent on the Windows host; 3-pass `pdflatex` + `bibtex` produces the exact paired PDF).
- **Engine version:** `MiKTeX-pdfTeX 4.21 (MiKTeX 25.4)`.
- **Build diagnostics:** 0 undefined or multiply-defined references/citations, 0 `??` in `pdftotext`, 0 overfull `\hbox` (0 > 5 pt).
- **Page counts:**
  - Committed preprint build (`[preprint,12pt]`): **10 pages**.
  - Measured published-length estimate (`[final,5p,times,twocolumn]` test build outside repo): **4 pages** (concise Letter length, well within ~5–7 pp project target).
- **File digests (exact paired build from committed `main.tex`):**
  - `report/L12/revised/main.tex`: `cf0c413bad68c33b31d709732519e7c20863d822683ce6ca1675e4e7736c0d8e` (21,148 bytes)
  - `report/L12/revised/main.pdf`: `6ad2c670bda0cd74dd6e15fa01e868b8cf2fdf5ad620ca95a6427f1c6dfdd62d` (439,149 bytes, 10 pages)

---

## 4. Change List by Section (relative to `report/L12/submission/main.tex`)

- **Abstract:** Preserved every mathematical claim, $N=1$ counterexample ($8/25 < 26/81$), $U/L \le 4.02$, and exact-arithmetic vs. float64/midpoint-quadrature distinction (191 words); explicit $\|\cdot\|_2$ norm; replaced "supplementary technical version" with "archived technical report".
- **§1 Introduction (`sec:intro`):** Replaced `papers/L12/AUDIT.md` → `report/L12/AUDIT.md`; added one sentence stating the exact overlap with Section S4.1 (P17 paragraph) of the companion L18 framework Supplement (`paper/supplement.pdf`) and pointing to `report/L12/main.tex` Section 2.
- **§2 Setting and Main Result (`sec:main`):** Promoted the inline Bloch-ball / prior / noisy-POVM / integer-allocation setup into titled Assumption 1 (`assump:qubit`, items `(a)`–`(c)`) with every symbol defined before use and a standalone non-assumptions sentence; added Definition 1 (`def:bayes-risk`); stated Theorems 1–2 (`thm:enclosure`, `thm:cert`) under Assumption 1 with `:=` definitions, explicit domains, and `"for every"` (replacing `"for any"`); structured Theorem 1's proof into labelled Steps 1–3 and resolved three symbol clashes ($C \to \Sigma_0$, $B \to K$, $D \to \Lambda$, and upright Beta function $\mathrm{B}$); in Remark 1 (`rem:integer-gap`) explicitly stated the binding §274 relaxed-$U$ scope (any continuous-relaxation reduction of $U$ over uniform is a reduction of relaxed $U$ only, never of $R$ or integer counts); in Remark 2 (`rem:scope`) added the one-line Cauchy--Schwarz reason for $U/L > 1$ and explicit scope exclusions (incl. no finite-shot multi-qubit certificate).
- **§3 Exact Finite-Shot Examples and Supporting Numerics (`sec:example`):** Replaced `papers/L12/main.tex` → `report/L12/main.tex`; added explicit $\|\cdot\|_2$ norm and `float64` qualifier in Table 1 caption; preserved every rational and decimal value verbatim.
- **§4 Limitations and Related Work (`sec:limitations`):** Replaced `papers/L12/main.tex` → `report/L12/main.tex` and `HUMAN_GATE.md` → `report/L12/submission/HUMAN_GATE.md`; added Elsevier placeholder paragraphs (`CRediT authorship contribution statement`, `Declaration of competing interest`, `Funding`) and `Data and code availability` with exact PR/SHA provenance pointers.

---

## 5. Open `[HUMAN: ...]` Items

- `[HUMAN: author names, author order, corresponding author, and institutional affiliations]`
- `[HUMAN: CRediT authorship contribution statement]`
- `[HUMAN: funding and competing interests declarations]`
- `[HUMAN: separate Highlights file (3–5 bullets, ≤ 85 chars each; 4 drafts in report/L12/submission/CHECKLIST.md) and cover letter]`
- `[HUMAN: venue significance judgment (PLA vs. any human-selected fallback)]`
- `[HUMAN: confirm AI model versions, human review, editing, and full responsibility in the Generative-AI declaration]`
- `[HUMAN: licence choice, subscription vs. Gold OA route, and any APC/institutional agreement verification]`
- `[HUMAN: promotion from archived/M6 to M7, arXiv posting, and formal submission]`
