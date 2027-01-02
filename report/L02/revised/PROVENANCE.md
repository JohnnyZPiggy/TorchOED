# Provenance and Journal-Fit Audit — L02 (`report/L02/revised/`)

**Provisional profile:** *Applied Mathematics Letters* (Elsevier; Letter) — **fit unresolved (`BLOCKED-with-draft` / `NEEDS_SCIENTIST` from `#2444` and `#2550`)**. This is an internal editorial revision inside the repository, **not** a submission, venue commitment, M7 promotion, authorship decision, arXiv posting, or editor contact.

---

## 1. Step 1 — Journal-Fit Audit (checked 2027-01-02 UTC)

- **Journal:** *Applied Mathematics Letters* (AML; Elsevier, ScienceDirect).
- **Official URLs:**
  - Journal homepage / Aims & Scope: https://www.sciencedirect.com/journal/applied-mathematics-letters
  - Guide for Authors: https://www.sciencedirect.com/journal/applied-mathematics-letters/publish/guide-for-authors
  - Open Access Options: https://www.sciencedirect.com/journal/applied-mathematics-letters/publish/open-access-options
  - Elsevier LaTeX instructions: https://www.elsevier.com/latex
  - Elsevier Generative AI Policy for Journals: https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals
  - Elsevier Article Sharing / Preprint Policy: https://www.elsevier.com/about/policies-and-standards/sharing
- **Date checked:** 2027-01-02 UTC.
- **Article type:** Letter (brief applied mathematics paper).
- **Length limit:** Hard cap of **6 typeset journal pages** (including title, abstract, text, tables, and references); submissions exceeding 6 journal pages risk desk rejection.
- **Abstract / Highlights / Keywords rules:**
  - **Abstract:** Concise single paragraph (≤ 250 words; measured in `revised/main.tex`: 223 words).
  - **Keywords:** 3–6 keywords (5 included).
  - **Highlights:** Mandatory at submission (3–5 bullet points, ≤ 85 characters including spaces per bullet, uploaded separately).
- **LaTeX template / class:** `elsarticle.cls` (`\documentclass[preprint,12pt]{elsarticle}` for submission; `[final,5p,times,twocolumn]` used for published-length estimate).
- **Figure and bibliography rules:** No figures (1 table); numerical bibliography (`\bibliographystyle{elsarticle-num}`, pointing unchanged to `../references.bib`, 19 cited entries of 19 in `../references.bib`).
- **Preprint / prior publication policy:** Elsevier permits posting on non-commercial preprint servers and public institutional/code repositories prior to submission; the archived report in this public repository must be disclosed at submission (`[HUMAN: confirm disclosure wording]`).
- **Generative-AI policy:** AI tools cannot be listed as authors; substantive use in manuscript preparation must be disclosed in a dedicated section before the references; human authors must review, edit, and take full responsibility. Placeholder declaration kept without attesting human review.
- **Open-access route and mandatory fees:** Hybrid journal supporting traditional subscription publishing with **no mandatory APC** (optional Gold Open Access carries an APC; `[HUMAN: confirm current route/APC and institutional agreement]`).
- **Aims & scope fit & unresolved `#2444` / `#2550` blocker:** *Applied Mathematics Letters* publishes rapid, brief papers in applied mathematics (primarily differential equations and linear algebra) aimed at a wide mathematical audience, with a hard 6-page limit. While the revised draft fits at **6 estimated published pages** (`[final,5p,times,twocolumn]`), the prior fit assessments (`#2444` for AML; `#2550` for JCAM and *Optimization Letters*; recorded in `report/L02/REVIEW_RESPONSE.md`) ended **`NEEDS_SCIENTIST`** because: (1) distinctness relative to Ehrhardt & Roberts (*IMA J. Appl. Math.* 89(1), 254–278, 2024) and companion report L01 (§248) is narrow (two elementary linear-algebra constants $K$ and $E_{\text{grad}}$ tied to one entropy-regularized D-optimal design layer, with float64 outputs acting as numerical stopping indicators rather than rigorous enclosures); (2) frozen CPU benchmarks (`reports/p12-cg-adjoint/summary.md`, $p \le 30$) show CG backward is **10.0×–26.1× slower** than Woodbury with similar peak RSS, providing no large-$p$ crossover evidence to support AML's broad-significance bar; and (3) at 6 published pages the full draft sits right on AML's hard 6-page ceiling (leaving zero margin if reviewer revisions add text). This revision is therefore handed off as **`BLOCKED-with-draft`** pending a human Scientist venue/disposition decision.
- **Unresolved terms:** `[HUMAN: venue/disposition decision resolving #2444/#2550 (AML fit, distinctness vs. Ehrhardt & Roberts 2024 and L01, significance under negative p <= 30 CG timing, tight 6-page ceiling); author names/affiliations; CRediT; funding; competing interests; separate Highlights file; cover letter; AI-declaration confirmation; licence/OA route; M7/submission decision]`.

---

## 2. Basis and Evidence Cut-Off

- **Base `main` SHA:** `bd8f6219575111f5a4fc306f8b6459ea1de6d7e6`
- **Basis files (all originals in `report/L02/` kept byte-identical; no prior `submission/` package existed):**
  - `report/L02/main.tex` — git blob `2d0f2e895633d03a8df60128de13816c3e7403d6`
  - `report/L02/references.bib` — git blob `05986d34c3fa071c624d305e00e7d2cd230e3011`
  - `report/L02/README.md` — git blob `9abaadc0b71f59063b749698d11502c5c4bfd7c4`
  - `report/L02/AUDIT.md` — git blob `7751001df31db892177dcd050101830623fde006`
  - `report/L02/REVIEW_RESPONSE.md` — git blob `3f52ca9a2830c28140e250d4c57d52234282b8bb`
- **Evidence cut-off:** Evidence cutoff `7bb69db2` (M6 draft PR `#2427` `ee465259`; M6 technical revision PR `#2437` `59a7fccf`); `docs/P12_GATE.md` §248 (L01 prerequisite, PR `#1731`), §249 (entropic D layer, PR `#1741`), §251 (matrix-free CG adjoint, PR `#1798`), §252 (linear-criterion A/I layer, PR `#1776`), §255 (entropic A/I layer, PR `#1827`); `src/torchoed/solvers/differentiable.py`; `tests/test_entropic_d_layer_249.py`, `tests/test_entropic_cg_251.py`, `tests/test_linear_layer_252.py`, `tests/test_linear_finish_252.py`, `tests/test_entropic_linear_255.py`; `reports/p12-cg-adjoint/summary.md`.

---

## 3. Build, Pairing, and Digests

- **Build command (in `report/L02/revised/`):** `pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex` (MiKTeX `latexmk.exe` requires Perl, absent on the Windows host; 3-pass `pdflatex` + `bibtex` produces the exact paired PDF).
- **Engine version:** `MiKTeX-pdfTeX 4.21 (MiKTeX 25.4)`.
- **Build diagnostics:** 0 undefined or multiply-defined references/citations, 0 `??` in `pdftotext`, 0 overfull `\hbox` (0 > 5 pt).
- **Page counts:**
  - Committed preprint build (`[preprint,12pt]`): **15 pages**.
  - Measured published-length estimate (`[final,5p,times,twocolumn]` test build outside repo): **6 pages** (at AML's hard 6-page ceiling; no supplement required for current text, but zero margin for expansion).
- **File digests (exact paired build from committed `main.tex`):**
  - `report/L02/revised/main.tex`: `59ba893acc4d05ffcec752549e25f0611d01123d552178804c4c0b38a8ce0303` (36,286 bytes)
  - `report/L02/revised/main.pdf`: `0aa32e5fe68650a0848f363f311958c6a516a4a6525c85c0c2f8e9ab424ac013` (574,175 bytes, 15 pages)

---

## 4. Change List by Section (relative to `report/L02/main.tex`)

- **Preamble & Frontmatter:** Converted from `article` (`11pt`, `0.8in` geometry) to `elsarticle` (`[preprint,12pt]`, `\journal{Applied Mathematics Letters}`, `frontmatter`, 5 keywords, `\bibliographystyle{elsarticle-num}`, `\bibliography{../references}`).
- **Abstract:** Replaced `papers/L02/AUDIT.md` → `report/L02/AUDIT.md`; removed internal gate tags (`§251`, `§249`, `§252`, `§255`, `§248`, `PROVED`); preserved all mathematical claims, false-bound counterexample, float64 caveat, and negative CG timing result (223 words).
- **§1 Introduction (`sec:intro`):** Replaced `papers/L02/` → `report/L02/`; removed decorative bold and internal gate tags; updated `\paragraph{Relation to L01 and L18}` with one-sentence exact overlap descriptions for both L01 (`report/L01/main.tex`) and L18 Section 5.2 (`paper/main.tex`, paragraph *Entropic layers*).
- **§2 Setting and Supporting Entropic D Layer (`sec:setting`):** Promoted inline setup into titled Assumption 1 (`assump:entropic`, items `(a)`–`(c)`) defining every symbol ($p, m, q, d_\theta, \Theta, \tau, F, f_i, A_i, \Delta_m, M, B, L, a_i, d_i, U$) on the basis domain with a standalone non-assumptions sentence; stated Proposition 1 (`prop:entropic-d`) under Assumption 1.
- **§3 Main Results (`sec:main`):** Stated Theorems 1–2 (`thm:spectrum`, `thm:stop`) and Proposition 2 (`prop:lowrank`) under Assumption 1; replaced `"for any"` with `"for every"`; split `eq:spectrum` across two aligned lines to eliminate overfull; kept Remark 1 (`rem:float64-stop`) intact.
- **§4 Supporting Layers (`sec:supporting`):** Stated Propositions 3–4 (`prop:linear`, `prop:entropic-ai`) under Assumption 1; preserved the wide-$\mathcal{V}$ counterexample and the observed float64 flooring requirement (`120` wrong screenings in `1800` iterates; $g \leftarrow \max(g,0) + 64\,p\,\varepsilon_{64}\,\bar{\varphi}$).
- **§5–§7 Numerical Evidence, Limitations, Related Work, and End Matter:** Wrapped Table 1 (`tab:cg`) in `\resizebox{\columnwidth}{!}` and used `\path{...}` for test filenames (eliminating all overfull `\hbox`es); preserved all 6 benchmark rows, exact gate oracles, negative timing/RSS results, and all 19 citations; added Elsevier placeholder paragraphs (`CRediT`, `Declaration of competing interest`, `Funding`), `Data and code availability` with exact PR descriptions, and the Generative-AI declaration section before references.

---

## 5. Open `[HUMAN: ...]` Items

- `[HUMAN: BLOCKER — resolve #2444 / #2550 venue/disposition decision for L02: AML fit (distinctness vs. Ehrhardt & Roberts 2024 and L01, significance under negative p <= 30 CG timing 10.0x–26.1x slower than Woodbury, tight 6-page ceiling)]`
- `[HUMAN: author names, author order, corresponding author, and institutional affiliations]`
- `[HUMAN: CRediT authorship contribution statement]`
- `[HUMAN: funding and competing interests declarations]`
- `[HUMAN: separate Highlights file (3–5 bullets, ≤ 85 chars each) and cover letter]`
- `[HUMAN: confirm AI model versions, human review, editing, and full responsibility in the Generative-AI declaration]`
- `[HUMAN: licence choice, subscription vs. Gold OA route, and any APC/institutional agreement verification]`
- `[HUMAN: promotion from archived/M6 to M7, arXiv posting, and formal submission]`
