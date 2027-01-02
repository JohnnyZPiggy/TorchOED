# Provenance and Journal-Fit Audit — L14 (`report/L14/revised/`)

**Provisional profile:** *Pattern Recognition Letters* (Elsevier; Letter). This is an internal editorial revision inside the repository, **not** a submission, venue commitment, M7 promotion, authorship decision, arXiv posting, or editor contact.

---

## 1. Step 1 — Journal-Fit Audit (checked 2027-01-02 UTC)

- **Journal:** *Pattern Recognition Letters* (PRL; Elsevier, ScienceDirect; official publication of the International Association for Pattern Recognition, IAPR).
- **Official URLs:**
  - Journal homepage / Aims & Scope: https://www.sciencedirect.com/journal/pattern-recognition-letters
  - Guide for Authors: https://www.sciencedirect.com/journal/pattern-recognition-letters/publish/guide-for-authors
  - Elsevier LaTeX instructions: https://www.elsevier.com/latex
  - Elsevier Generative AI Policy for Journals: https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals
  - Elsevier Article Sharing / Preprint Policy: https://www.elsevier.com/about/policies-and-standards/sharing
- **Date checked:** 2027-01-02 UTC.
- **Article type:** Research Letter (concise article).
- **Length limit:** Strictly **≤ 7 published double-column pages** (including title, abstract, text, figures, tables, and references) in the journal layout.
- **Abstract / Highlights / Keywords rules:**
  - Abstract: concise single paragraph (≤ 250 words; measured in `revised/main.tex`: 208 words).
  - Highlights: mandatory, uploaded as a separate editable file (3–5 bullet points, ≤ 85 characters including spaces per bullet; draft preserved unchanged in `report/L14/submission/highlights.txt`: 4 bullets, 80–84 chars).
  - Keywords: 4–6 keywords (6 included).
  - Statement of Significance & Confirmation of Authorship: mandatory separate submission documents (`[HUMAN: complete before any submission]`).
- **LaTeX template / class:** `elsarticle` (`\documentclass[final,5p,times,twocolumn]{elsarticle}`).
- **Figure and bibliography rules:** Vector figures (`pgfplots` from `../figures/*.csv`); numerical bibliography (`\bibliographystyle{elsarticle-num}`, pointing unchanged to `../references.bib`).
- **Preprint / prior publication policy:** Elsevier permits posting on non-commercial preprint servers and institutional/code repositories prior to submission; the archived report in this public repository must be disclosed at submission (`[HUMAN: confirm disclosure wording]`).
- **Generative-AI policy:** AI tools cannot be listed as authors; substantive use in manuscript preparation must be disclosed in a dedicated section before references; human authors must review, edit, and take full responsibility. Placeholder declaration kept without attesting human review.
- **Open-access route and mandatory fees:** Hybrid journal supporting traditional subscription publishing with **no mandatory APC** (optional Gold Open Access carries an APC; `[HUMAN: verify current route/APC and institutional agreement]`).
- **Aims & scope fit:** *Pattern Recognition Letters* publishes concise articles in pattern recognition, machine learning, and representation learning. This empirical and negative-results letter documents a consistent failure regime of feature-geometry (`logdet`, `diversity`, `v_opt`) subset selection on frozen text embeddings with linear probes, controlled oracle and geometric ablations, and cross-backbone limits of pre-registered leverage diagnostics. It fits PRL's concise Letter format and emphasis on rigorous empirical evaluation within 4 published pages (≤ 7-page cap).
- **Unresolved terms:** `[HUMAN: author names/affiliations/institutional email, CRediT, funding, competing interests, Statement of Significance, Confirmation of Authorship, Highlights file upload, AI-declaration confirmation, licence/OA route, M7/submission decision]`.

---

## 2. Basis and Evidence Cut-Off

- **Base `main` SHA:** `ad8a5f100c0876ecb1c8c65550c4bb3843a0715e`
- **Basis files (all originals in `report/L14/` kept byte-identical):**
  - `report/L14/submission/main.tex` — git blob `70453efffa6a316eed70387e4e8b5ed3871dc450`
  - `report/L14/main.tex` — git blob `7bbdc631e39acb804067ed55a5ad44366a0155aa`
  - `report/L14/references.bib` — git blob `6b66434d9f1671fc1d6ed41c679a7bc241ab6d8c`
  - `report/L14/AUDIT.md` — git blob `3652f96bd7c82c392dbbb44d2b7bcf793ebd6ccc`
  - `report/L14/REVIEW_RESPONSE.md` — git blob `f062694bbf5547d35977b198084a251bf2162c5a`
  - `report/L14/submission/highlights.txt` — git blob `40c2cb63a308234cf0b848402049cff952e4ecdb`
  - `report/L14/submission/CHECKLIST.md` — git blob `4512f80f255ee4fbd56e9dbc89c2fb9ae9011b28`
- **Evidence cut-off:** `f50c806d` (M6 revision `903ce49c`); merged reports `reports/p14-w87*`, `reports/s-rq1-*`, `reports/l14-alpha-sensitivity/`; PRs `#1848`, `#1865`, `#2024`, `#2033`, `#2273`, `#2292`, `#2294`, `#2301`, `#2313`, `#2403`; `docs/P14_GATE.md` §287 (erratum `#2380`).

---

## 3. Build, Pairing, and Digests

- **Build command (in `report/L14/revised/`):** `pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex` (MiKTeX `latexmk.exe` requires Perl, which is not installed on the Windows host; 3-pass `pdflatex` + `bibtex` produces the exact paired PDF).
- **Engine version:** `MiKTeX-pdfTeX 4.21 (MiKTeX 25.4)`.
- **Build diagnostics:** 0 undefined or multiply-defined references/citations, 0 `??` in `pdftotext`, 0 overfull `\hbox` > 5 pt.
- **Measured published length:** **4 pages** in `[final,5p,times,twocolumn]` (≤ 7-page PRL limit).
- **File digests (exact paired build from committed `main.tex`):**
  - `report/L14/revised/main.tex`: `a6bd5bb4211eccfea6c2ace1008d87b72aec1dd5064bb60792a86a421e8cba21` (28,142 bytes)
  - `report/L14/revised/main.pdf`: `88d1023f76dd44646b03a176b1f9404464d3a42b3eca0ac9c66afcfa204239ed` (204,849 bytes, 4 pages)

---

## 4. Change List by Section (relative to `report/L14/submission/main.tex`)

- **Abstract:** Preserved every number, negative result, oracle-control label, and observational-association disclaimer; minor wording tightenings only.
- **§1 Introduction (`sec:intro`):** Replaced archived path `papers/L14/main.tex` → `report/L14/main.tex`; added one sentence noting overlap with Section 7 of the companion L18 framework manuscript (`paper/main.tex`); removed internal gate tag (`docs/P14_GATE.md` §287) and cutoff SHA from prose (kept in Data & Code Availability).
- **§2 Experimental Setting and Diagnostics (`sec:setting`):** Renamed subset/pool label distributions $p_S(c), p_P \to \pi_S(c), \pi_P$ to avoid symbol clash with feature dimension $p$; replaced internal report names `p14-w87-v`/`groups` in prose with descriptive names (`v_opt` and cluster-quota runs).
- **§3 Pure-Greedy Coverage Limit (`sec:theory`):** Removed internal tag `(Gate §287)` from section title and Theorem 1 title; formatted Assumption 1 with items `(a)`–`(d)`, explicit domain $a \in [0,1]$, `:=` definitions, and a standalone non-assumptions sentence; replaced `\acc(D)`/`\acc(R)` with `\acc(S_D)`/`\acc(S_R)` to remove the symbol clash with radius $R$; clarified the $d=0, k=1$ $0/0$ edge case; replaced `papers/L14/main.tex` → `report/L14/main.tex` and removed internal tags (`\S287(d)`, `erratum #2380`) from Remark 1 prose (kept in Data & Code Availability and `% src:`).
- **§4 Failure Regime and Negative Repairs (`sec:repairs`):** Replaced `papers/L14/main.tex` → `report/L14/main.tex` in Table 1 caption; replaced `c=77` with `77` $k$-means++ clusters (removing clash with class index $c$); moved PR numbers (`#1848`, `#2033`, `#2292`, `#2301`, `#2403`) out of prose/Table 2 caption into Data & Code Availability; replaced raw Unicode em-dash `—` in Table 2 with LaTeX `---`. Every number preserved.
- **§5 Prospective Diagnostics and Second Backbone (`sec:prosp`):** Moved PR numbers (`#2273`, `#2294`, `#2313`, `#2024`) out of prose/Table 3 caption into Data & Code Availability. Every number preserved.
- **§6 Related Work, Limitations, and Conclusion (`sec:rel-lim`):** Added explicit Elsevier placeholder paragraphs (`CRediT authorship contribution statement`, `Declaration of competing interest`, `Funding`) before `Data and code availability` and the `Declaration of generative AI` placeholder; consolidated all PR, report, and gate §287 provenance pointers in `Data and code availability`.

---

## 5. Open `[HUMAN: ...]` Items

- `[HUMAN: author names, author order, corresponding author, institutional affiliations, and institutional email]`
- `[HUMAN: CRediT authorship contribution statement]`
- `[HUMAN: funding and competing interests declarations]`
- `[HUMAN: PRL Statement of Significance and signed Confirmation of Authorship form]`
- `[HUMAN: confirm AI model versions, human review, editing, and full responsibility in the Generative-AI declaration]`
- `[HUMAN: separate Highlights file (3–5 bullets, ≤ 85 chars each) for Editorial Manager]`
- `[HUMAN: licence choice, subscription vs. Gold OA route, and any APC/institutional agreement verification]`
- `[HUMAN: promotion from archived/M6 to M7, arXiv posting, and formal submission]`
