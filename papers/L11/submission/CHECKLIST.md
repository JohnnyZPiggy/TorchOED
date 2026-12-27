# Submission Checklist — L11 (*Statistics & Probability Letters*)

## 1. Journal & Formatting Checks (checked 2026-12-27 UTC)
- **Journal:** *Statistics & Probability Letters* (Elsevier; Letter).
- **Guide for Authors URL:** https://www.sciencedirect.com/journal/statistics-and-probability-letters/publish/guide-for-authors (checked 2026-12-27 UTC).
- **Limits stated in Guide for Authors:**
  - **Length:** strictly limited to **6 published journal pages** (approx. 13 double-spaced typed pages), including references, figures, and tables.
  - **Abstract:** concise single paragraph (typically 100–250 words), no undefined abbreviations or unreferenced citations.
  - **Highlights:** mandatory; 3–5 bullet points (concise; ≤ 85 characters per bullet; ≤ 50–85 chars). Draft highlights for the submission portal:
    - *Skewed priors collapse Bhattacharyya surrogate designs to ratio 0.*
    - *General nonuniform-prior ratio guarantee decays as 1/(2 log(1/pi_min)).*
    - *Computable small-D certificates tighten K=3 bounds to 0.995784 median.*
    - *Full proofs and enclosures supplied in companion technical version.*
  - **Keywords:** 4–6 keywords (5 included in `submission/main.tex`).
- **LaTeX class:** `elsarticle` (`\documentclass[preprint,12pt]{elsarticle}` for submission; `\bibliographystyle{elsarticle-num}`).
- **Measured page counts:**
  - `papers/L11/submission/main.pdf` (`[preprint,12pt]`): **8 pages** (0 undefined refs/citations, 0 overfull boxes > 5pt).
  - Published-page estimate (`[final,5p,times,twocolumn]` test build): **4 pages** (≤ 6-page journal limit).
  - Full technical version `papers/L11/main.pdf`: **17 pages** (0 undefined refs/citations, 0 overfull boxes > 5pt; supplementary material).

## 2. Publication Route & Generative-AI Policy (checked 2026-12-27 UTC)
- **APC / Subscription route:** Hybrid journal offering traditional subscription publishing (no APC) or optional Gold Open Access (indicative list APC ~USD 3,140 excluding local taxes and institutional/transformative agreements; `[HUMAN: verify exact current fee/waiver on ScienceDirect at acceptance]`).
- **Elsevier Generative-AI Policy URL:** https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals (checked 2026-12-27 UTC).
- **Policy summary:** AI tools cannot be listed as authors; substantive use in manuscript preparation must be disclosed in a dedicated section (*Declaration of generative AI and AI-assisted technologies in the manuscript preparation process*) before references, and human authors must review, edit, and take full responsibility for the published article. Draft disclosure with `[HUMAN: ...]` blanks is included in both `main.tex` and `submission/main.tex` without claiming human verification has occurred.

## 3. arXiv-Readiness Checklist (do not upload or archive into repo)
- **Files to bundle (full technical version):** `papers/L11/main.tex`, `papers/L11/references.bib`, `papers/L11/figures/fig1_bound.csv`, `papers/L11/figures/fig1_quad.csv`, `papers/L11/figures/fig1_finite_p.csv`, `papers/L11/figures/fig2_regret_map.csv`, `papers/L11/figures/fig3_*.csv` (and compiled `.bbl` if required by arXiv).
- **Archive command (run outside repo):** `tar -czf l11_arxiv.tar.gz -C papers/L11 main.tex references.bib figures/*.csv`
- **arXiv license choice:** `[HUMAN: select CC BY 4.0 / arXiv non-exclusive license]`

## 4. Data & Code Availability Draft
All scripts, frozen inputs, gate verifications (`docs/P16_GATE.md`), and merged numerical reports (`reports/s-rq2-*`) are publicly available at https://github.com/JohnnyZPiggy/TorchOED at evidence cutoff `f50c806d` and M6 revision `299461cb` (base of this package `a5cde79f`).

## 5. Human-Only Decisions (M7 Gate — #2399)
- Author list, author order, and corresponding author
- Institutional affiliations and addresses
- CRediT authorship contribution statement
- Competing interests and funding declarations
- Final wording of the generative-AI declaration and confirmation of human verification
- License choice (arXiv and journal), subscription vs. OA route, and any fees
- Promotion from M6 to M7, arXiv posting, and formal journal submission

## 6. Final-Review Items & Metadata Verification
- **Sason & Verdú (2016) metadata check (2026-12-27 UTC):** Verified against IEEE DOI https://doi.org/10.1109/TIT.2016.2603151 and arXiv https://arxiv.org/abs/1508.00335 — Igal Sason and Sergio Verdú, "$f$-Divergence Inequalities", *IEEE Trans. Inf. Theory* 62(11):5973–6006 (Nov. 2016). Matches `papers/L11/references.bib` (`sason2016fdivergence`).
- **Base SHA:** `a5cde79f` (head SHA recorded in PR `ENGINEER_HANDOFF`).

| Item | Status | Location | Note |
|---|---|---|---|
| T1 (Thm 1(a) KL identity) | PASS | `main.tex:125,146`; `submission/main.tex:69` | Restricted to $Q \ll P$ with $\KL(Q\|P)<\infty$ in statement and proof. |
| T2 (ties in maximizers) | PASS | `main.tex:103`; `submission/main.tex:63` | Support contained in $\arg\max_T c_T$ (not necessarily a single target). |
| T3 (fixed-family ratio) | PASS | `main.tex:182`; `submission/main.tex:90` | Added $I^* > 0$, $\KL(Q_{\lambda_2}\|P) > 0$ qualifier wherever ratio appears. |
| T4 (product allocation) | PASS | `main.tex:268,275`; `submission/main.tex:144` | Stated conditional independence given $k$ in Prop. 1(c) and §305 text. |
| T5 (Sason–Verdú 2016) | PASS | `references.bib:66`; `main.tex:516`; `submission/main.tex:180` | Verified metadata; explicitly contrasted with Kolchinsky–Tracey and Sason–Verdú. |
| T6 (lead & headline) | PASS | `main.tex:53,61,410`; `submission/main.tex:34,172` | Leads with §298→§296→§326–§331; non-§330 headline; float64 widening qualified everywhere. |
| T7 (SPL package) | PASS | `submission/{main.tex,main.pdf,cover_letter_draft.md,CHECKLIST.md}` | 8 pp preprint / 4 pp `[final,5p]` (≤ 6 pp limit); 0 undef refs, 0 overfull > 5pt. |
| F1 (Papers CI) | PASS | `.github/workflows/papers.yml:27,33-36` | Added `texlive-publishers` and `papers/*/submission/main.tex` to compile loop. |
