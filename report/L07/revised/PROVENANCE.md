# Provenance and Journal-Fit Audit — L07 (`report/L07/revised/`)

**Provisional profile:** *Journal of Statistical Planning and Inference* (Elsevier; full research article). This is an internal editorial revision inside the repository, **not** a submission, venue commitment, M7 promotion, authorship decision, arXiv posting, or editor contact. The alternative concise ORL profile `report/L07/submission-orl/` is preserved byte-identical as archived.

---

## 1. Step 1 — Journal-Fit Audit (checked 2027-01-02 UTC)

- **Journal:** *Journal of Statistical Planning and Inference* (JSPI; Elsevier, ScienceDirect).
- **Official URLs:**
  - Journal homepage / Aims & Scope: https://www.sciencedirect.com/journal/journal-of-statistical-planning-and-inference
  - Guide for Authors: https://www.sciencedirect.com/journal/journal-of-statistical-planning-and-inference/publish/guide-for-authors
  - Elsevier LaTeX instructions: https://www.elsevier.com/latex
  - Elsevier Generative AI Policy for Journals: https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals
  - Elsevier Article Sharing / Preprint Policy: https://www.elsevier.com/about/policies-and-standards/sharing
- **Date checked:** 2027-01-02 UTC.
- **Article type:** Full research article.
- **Length limit:** No rigid published-page cap for full research articles (unlike Letters); manuscripts should be concise and well-structured with complete proofs where appropriate.
- **Abstract / Highlights / Keywords rules:**
  - **Abstract:** Unsectioned single paragraph, ≤ 250 words (measured here: **202 words**).
  - **Keywords:** 3–6 keywords immediately following the abstract (`\begin{keyword}...\end{keyword}` with `\sep`; **6 keywords** included).
  - **Highlights:** Mandatory at submission (3–5 bullet points, ≤ 85 characters including spaces per bullet, uploaded as a separate file in Editorial Manager; draft highlights in `report/L07/submission/CHECKLIST.md`).
- **LaTeX template / class:** `elsarticle.cls` (`\documentclass[preprint,12pt]{elsarticle}` for review/submission; `\bibliographystyle{elsarticle-num}` referencing `../references.bib`).
- **Figure and bibliography rules:** Vector figures (TikZ/pgfplots embedded here, referencing `../figures/fig1_cert_gap.csv` and `../figures/fig2_screen_ratios.csv`) or high-resolution EPS/PDF/TIFF; numbered Elsevier bibliography style (`elsarticle-num`).
- **Preprints / prior publication policy:** Elsevier permits sharing of electronic preprints anywhere at any time (including public repositories) and does not treat an electronic preprint or repository technical report as prior publication; upon publication, the preprint should be updated with the DOI.
- **Generative-AI policy:** Generative AI tools cannot be listed as authors. Substantive use in manuscript preparation must be disclosed in a dedicated section (*Declaration of generative AI and AI-assisted technologies in the manuscript preparation process*) placed immediately before the references; human authors must review, edit, and assume full responsibility for the content.
- **Open-access route and mandatory fees:** Hybrid journal. The traditional **subscription route carries no submission charge and no mandatory publication fee (no APC)**. Optional Gold Open Access carries an APC (list price ~USD 3,170–3,230 excluding taxes; `[HUMAN: confirm current APC / institutional agreement if OA is ever chosen]`).
- **Aims & scope fit (3 sentences):** *Journal of Statistical Planning and Inference* bridges classical statistical inference and experimental design with modern computational methodology. L07 develops finite-scenario standardized maximin D-, A-, and I-optimality certificates from inexact local solves, proves all-optima safe candidate screening rules (including a condition-number-free leverage rule), and establishes a-posteriori binary64 full-set certification envelopes tested up to $m = 10^6$ candidates. With complete proofs restored inline for JSPI's full-article format, the paper fits JSPI's experimental-design and computational-statistics scope directly.
- **Overlap with L18 flagship (`paper/`):** Stated explicitly in §1 Introduction: the flagship framework paper (`paper/`) summarizes these maximin certificates and lazy-scan benchmarks as part of the broader TorchOED architecture, whereas this revised article provides the self-contained proofs, screening theory, and full numerical audit.

---

## 2. Basis and Evidence Cut-Off

- **Base `main` SHA:** `af91487789e057f4ed0f02153f0c29cac2dd758d`
- **Source files used (all originals byte-identical):**
  - `report/L07/submission/main.tex` (git blob `2d4f9f67f2fa47ceeadbff0110e26860a0ce425a`, 350 lines; JSPI package after PR #2647 `080e5130`)
  - `report/L07/main.tex` (git blob `deeb9521d39fee3341938f541229b830e20c0ae4`, 585 lines; full technical version used to restore self-contained proofs, $K=1$ formulas, assembly-perturbation proof / I counterexample, and Appendix A scalar rational oracles)
  - `report/L07/AUDIT.md`, `report/L07/REVIEW_RESPONSE.md`, `report/L07/submission/CHECKLIST.md` (claim/evidence record)
  - `report/L07/references.bib` (referenced via `../references`)
  - `report/L07/figures/fig1_cert_gap.csv`, `report/L07/figures/fig2_screen_ratios.csv` (referenced via `../figures/*.csv`)
- **Alternative profile note:** `report/L07/submission-orl/` (concise *Operations Research Letters* profile) remains unchanged in the archive.
- **Evidence cut-off:** Repository evidence cutoff `f50c806d`, M6 revision `f8d60159`; `docs/P3_GATE.md` (§§161–165, 299, 302–303, 306, 308, 310–311, 315, 317, 322–324, 332–333); `reports/l07-fullset-audit/`, `reports/s1-certified-lazy-gpu/` (#2204), `reports/s1-maximin-i/` (#2281), `reports/s1-maximin-lev-screen/` (#2344), `reports/s1-maximin-lev-screen2/` (#2351), `reports/s1-maximin-inactive-cert/` (#2360), `reports/s1-deletion-308/` (#2155), `reports/p3-maximin-active-set-stalls/` (#1992).

---

## 3. Build, Pairing, and Diagnostics

- **Build command (run in `report/L07/revised/`):**
  ```powershell
  pdflatex -interaction=nonstopmode main.tex
  bibtex main
  pdflatex -interaction=nonstopmode main.tex
  pdflatex -interaction=nonstopmode main.tex
  ```
  *(Note: `latexmk` was unavailable on this Windows host due to missing `perl`; three-pass `pdflatex` + `bibtex` produced a fully converged build with 0 undefined/multiply-defined references or citations.)*
- **TeX engine version:** `MiKTeX-pdfTeX 4.21 (MiKTeX 25.4)` / `MiKTeX pdfTeX-1.40.27`
- **File hashes and pairing:**
  - `report/L07/revised/main.tex` SHA-256: `e3d5ec2b287af124565f75ec3b386a14292c7ceaf09eb8595d4b0d34f37b47b9` (48,486 bytes, 398 lines; post-A1)
  - `report/L07/revised/main.pdf` SHA-256: `962910f82b8c7f7ba94ae6e4b7dde1c9352352f84d2c1f9e99538c75a92eb0f1` (586,433 bytes; post-A1)
- **Build diagnostics:**
  - Preprint page count (`[preprint,12pt]`): **18 pages** (JSPI has no Letter page limit).
  - Undefined / multiply-defined references or citations: **0**
  - `??` in `pdftotext`: **0**
  - Overfull `\hbox` (> 5 pt): **0** (total overfull `\hbox`: **0**)

---

## 4. Change List by Section (`report/L07/submission/main.tex` + restored `report/L07/main.tex` → `report/L07/revised/main.tex`)

- **Preamble:** Removed `cleveref` dependency and replaced `\cref`/`\Cref` with explicit `Theorem~\ref{...}`, `Proposition~\ref{...}`, `Corollary~\ref{...}`, `Assumption~\ref{...}`, `Remark~\ref{...}`, `Section~\ref{...}`, `Table~\ref{...}`, `Figure~\ref{...}` (preserving identical `[theorem]` shared numbering while avoiding the TeX Live 2025 `cleveref` shared-counter naming bug).
- **Abstract:** Tightened wording (202 words ≤ 250-word JSPI limit); preserved all numbers and binary64 conditional caveat.
- **§1 Introduction (`sec:intro`):** Updated archived technical report path from `papers/L07/main.tex` to `report/L07/main.tex`; added one-sentence overlap statement with the L18 flagship (`paper/`).
- **§2 Problem and notation (`sec:notation`):** Formatted Assumption 1 (`ass:adm`) as an itemized block `(a)`–`(b)` with explicit non-assumptions sentence immediately following; added explicit existence argument via compactness of $\Delta_\cS$ and semicontinuity of $\Psi$ and $J$; eliminated sentence-initial symbol in `\emph{Sensitivities.}`.
- **§3 Duality-gap certificates (`sec:certs`):** Added explicit positivity check $\bar S \ge C_{\mathrm{lo}}(w) > 0$ in `thm:cert-ai` proof and bounded intervals $\beta_{\mathrm{D}}, \beta_{\mathrm{AI}} \in (0,1]$; pointed to Appendix A (`app:oracles`) for exact scalar rational oracles.
- **§4 Safe candidate screening (`sec:screen`):**
  - `thm:screen-d`: renamed eigenvalue index $r \to j$ in the proof to avoid clashing with $r := \bar S / C_{\mathrm{lo}}(w)$ in `thm:screen-a`; added explicit proof that $w_i^* < 1$ in Step 3 so $w^* + t(w^* - e_i) \in \Delta_\cS$.
  - `thm:screen-a`: **restored complete self-contained proof** (Part 1 A-optimality with explicit Slater condition; Part 2 I-optimality via congruence $B_k = R_k R_k^\top$) from `report/L07/main.tex` Appendix A in the unified notation of `submission/main.tex`.
  - `prop:lev-screen`: **restored complete self-contained proof** (Part 1 A-optimality via matrix identity and Cauchy--Schwarz; Part 2 I-optimality via congruence) from `report/L07/main.tex` Appendix A.
  - `rem:k1`: **restored explicit $K=1$ specialization formulas** for `thm:screen-d` and `prop:lev-screen` from `report/L07/main.tex` `sec:screen-lit` and the $(1 - 10^{-12})$ float64 safety-margin note.
- **§5 Floating-point certification (`sec:fp`):** **Restored** assembly-perturbation proof sketch, explicit $2\times 2$ counterexample showing $(1\pm\delta_k)^2$ fails for I-optimality ($\hat M = I_2, B = \operatorname{diag}(1,100), M = [[1,0.1],[0.1,1]], f=(1,0)^\top$), and the balanced-tree scale note ($\gamma_{22} \approx 2.44 \times 10^{-15}$ vs sequential $\approx 1.1 \times 10^{-10}$) from `report/L07/main.tex`. Replaced internal `Gate \S` column in Table 1 (`tab:fp-assumptions`) with `Scope` (referencing the paper's theorems/propositions; gate mapping kept in Data and Code Availability).
- **§6 Numerical evidence and negative findings (`sec:exp`):** Replaced internal tags (`B8`, `#2204`, `#2281`, `#2344`, `#2351`, `#2360`, `#1992`) in prose, Figure 1 axis labels, and Table 3 caption with descriptive report names (full PR/issue provenance retained in Data and Code Availability).
- **§7 Related work and conclusion (`sec:related`):** Updated archived path to `report/L07/main.tex`; expanded Data and Code Availability with all committed `Fraction`/`mpmath` oracle test paths and merged report/PR identifiers.
- **Appendix A (`app:oracles`):** **Restored** exact $p = 1$ scalar verification oracles ($K=m=2, p=1, w=(1/4,3/4)$, $\beta_{\mathrm{D}} = 7\sqrt{91}/118 \approx 0.565896 \le 7/10$, $\beta_{\mathrm{AI}} = 14/29 \le 7/10$) from `report/L07/main.tex` Appendix A.
- **A1:** scale note made consistent with η of Theorem 12 (γ₃₃ ≈ 3.66e-15 at m = 10⁶; archived γ₂₂ value attributed to a pure pairwise tree); Step 3 contradiction of Theorem 5 stated exactly; Architect amendment, #2695.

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
- The archived `report/L07/main.tex` and `docs/P3_GATE.md` §315(e) carry the pure-pairwise-tree depth; left unchanged (archive byte-identity).
