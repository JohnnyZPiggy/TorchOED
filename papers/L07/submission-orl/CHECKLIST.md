# Submission Checklist — L07 (*Operations Research Letters*)

## 1. Journal & Formatting Checks (checked 2026-12-29 UTC)
- **Journal:** *Operations Research Letters* (Elsevier; short methodological article). Distinct from L01 (also prepared for ORL): no shared claim, no companion cross-reference. Full JSPI package (`papers/L07/submission/`) and technical version (`papers/L07/main.tex`) are preserved byte-unchanged.
- **Guide for Authors URL:** https://www.sciencedirect.com/journal/operations-research-letters/publish/guide-for-authors (checked 2026-12-29 UTC).
- **Limits stated in Guide for Authors:**
  - **Length:** strictly **≤ 8 published journal pages**; lengthy proofs and supplementary material may be placed in an online appendix.
  - **Abstract:** concise standalone paragraph (150–250 words; 198 words in `submission-orl/main.tex`; no undefined acronyms).
  - **Keywords:** up to 6 keywords (6 included in `submission-orl/main.tex`).
  - **Highlights:** mandatory; 3–5 bullets, ≤ 85 characters each (no claim stronger than the paper):
    - *Duality certificates for finite-scenario maximin D/A/I with inexact local optima.* (81 chars)
    - *Safe screening rules valid at positive duality gap without uniqueness assumptions.* (82 chars)
    - *A kappa-free leverage rule for screening in maximin A- and I-optimal design.* (76 chars)
    - *Conditional binary64 ratios above 1 - 1e-6 on a structured p = 2, m = 10^6 benchmark.* (85 chars)
- **LaTeX class:** `elsarticle` (`\documentclass[preprint,12pt]{elsarticle}`, `\bibliographystyle{elsarticle-num}`).
- **Measured page counts:**
  - `papers/L07/submission-orl/main.pdf` (`[preprint,12pt]`): **10 pages** (0 undefined refs/citations, 0 overfull boxes > 5pt).
  - Published-page estimate (`[final,5p,times,twocolumn]` test build): **5 pages** (≤ 8 journal-page limit; 0 undefined, 0 overfull > 5pt).
  - Full technical version `papers/L07/main.pdf`: **17 pages** (unchanged; online appendix / supplementary material).

## 2. Publication Route, Preprint & Generative-AI Policy (checked 2026-12-29 UTC)
- **APC / Subscription route:** Hybrid journal (checked https://www.sciencedirect.com/journal/operations-research-letters on 2026-12-29 UTC). **Preferred:** traditional subscription route (no mandatory APC). Optional Gold Open Access requires an APC (`[HUMAN: check current APC on the journal's open-access page]`); institutional agreements/waivers may apply.
- **Preprint / arXiv policy:** Elsevier permits posting unreviewed preprints on arXiv prior to or during submission and updating with the Accepted Manuscript (not the publisher PDF) after acceptance, linking via DOI.
- **Generative-AI policy:** Checked https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals on 2026-12-29 UTC. Brief quote: *"During the preparation of this work, the author(s) used [NAME OF TOOL / SERVICE] in order to [REASON]. After using this tool/service, the author(s) reviewed and edited the content as needed and take(s) full responsibility for the content of the published article."* Draft disclosure with `[HUMAN: ...]` blanks included in `submission-orl/main.tex`.

## 3. arXiv-Readiness Checklist (do not upload or archive into repo)
- **Files (full technical version):** `papers/L07/main.tex`, `papers/L07/references.bib`, `papers/L07/figures/fig1_cert_gap.csv`, `papers/L07/figures/fig2_screen_ratios.csv` (plus `.bbl` if required).
- **Archive command (run outside repo):** `tar -czf l07_arxiv.tar.gz -C papers/L07 main.tex references.bib figures/*.csv`
- **arXiv licence:** `[HUMAN: select CC BY 4.0 / arXiv non-exclusive licence]`

## 4. References Check (18 entries cited by `submission-orl/main.tex`; verified in M6 `papers/L07/AUDIT.md` & `REVIEW_RESPONSE.md` B1)
All 18 entries in `papers/L07/references.bib` are cited by `submission-orl/main.tex` and verified against official publisher landing pages / DOIs: `dette1997standardized`, `dette2007maximin`, `pronzato2003removing`, `harman2007improvements`, `pronzato2013delimitation`, `harman2019removal`, `pronzato2021removing`, `sagnol2023fast`, `duarte2018algorithm`, `chen2017standardized`, `masoudi2017application`, `masoudi2019metaheuristic`, `vandenberghe1998determinant`, `nesterov2005smooth`, `lacostejulien2015global`, `elghaoui2010safe`, `ndiaye2017gap`, `rump2010verification`.
