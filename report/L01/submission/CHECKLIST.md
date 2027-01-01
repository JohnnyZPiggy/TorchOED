# Submission Checklist — L01 (*Operations Research Letters*)

## 1. Journal & Formatting Checks (checked 2026-12-28 UTC)
- **Journal:** *Operations Research Letters* (Elsevier; short methodological paper).
- **Guide for Authors URL:** https://www.sciencedirect.com/journal/operations-research-letters/publish/guide-for-authors (checked 2026-12-28 UTC).
- **Limits stated in Guide for Authors:**
  - **Length:** strictly ≤ **8 journal pages**; proofs and supplemental material may be placed in an online appendix.
  - **Abstract:** ≤ 250 words; standalone, no undefined acronyms.
  - **Keywords:** 3–6 keywords (5 included in `submission/main.tex`).
  - **Highlights:** mandatory; 3–5 bullets, ≤ 125 characters each (no claim stronger than the paper):
    - *Computable exact-arithmetic certificate for exact support and uniqueness of D-optimal designs.*
    - *Combines Lambert-W enclosures, full column rank of the rank-one basis, and a positivity margin.*
    - *Explicit C1 family (p=2, m=3) whose unique optimal information matrix lacks a directional derivative.*
    - *Float64 certified=True is an empirical observation; no machine-proof or runtime claim is made.*
- **LaTeX class:** `elsarticle` (`\documentclass[preprint,12pt]{elsarticle}`, `\bibliographystyle{elsarticle-num}`).
- **Measured page counts:**
  - `papers/L01/submission/main.pdf` (`[preprint,12pt]`): **8 pages** (0 undefined refs/citations, 0 overfull boxes > 5pt).
  - Published-page estimate (`[final,5p,times,twocolumn]` test build): **4 pages** (≤ 8 journal-page limit).
  - Full technical version `papers/L01/main.pdf`: **7 pages** (0 undefined refs/citations; supplementary/technical version).

## 2. Publication Route, Preprint & Generative-AI Policy (checked 2026-12-28 UTC)
- **APC / Subscription route:** Hybrid journal (checked https://www.sciencedirect.com/journal/operations-research-letters/publish/open-access-options on 2026-12-28 UTC). **Preferred:** traditional subscription route (no mandatory APC). Optional Gold Open Access requires an APC (`[HUMAN: check current APC amount on the journal's open-access page]`); institutional transformative agreements or waivers may apply.
- **Preprint / arXiv policy:** Elsevier permits posting unreviewed preprints on arXiv before or during submission and updating with the Accepted Manuscript (not the publisher PDF) after acceptance, linking via DOI upon publication.
- **Generative-AI policy:** Checked https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals on 2026-12-28 UTC. Brief quote: *"During the preparation of this work, the author(s) used [NAME OF TOOL / SERVICE] in order to [REASON]. After using this tool/service, the author(s) reviewed and edited the content as needed and take(s) full responsibility for the content of the published article."* AI tools cannot be listed as authors; substantive use must be disclosed in a dedicated section (draft with `[HUMAN: ...]` blanks included in `submission/main.tex`).

## 3. arXiv-Readiness Checklist (do not upload or archive into repo)
- **Files (full technical version):** `papers/L01/main.tex`, `papers/L01/references.bib` (plus compiled `.bbl` if required by arXiv).
- **Archive command (run outside repo):** `tar -czf l01_arxiv.tar.gz -C papers/L01 main.tex references.bib`
- **arXiv licence:** `[HUMAN: select CC BY 4.0 / arXiv non-exclusive licence]`

## 4. References Check (checked 2026-12-28 UTC via Crossref DOI API)
All 11 entries cited in `submission/main.tex` resolved against `https://api.crossref.org/works/<DOI>` on 2026-12-28 UTC:
- `kiefer1960equivalence` (10.4153/CJM-1960-030-4), `kiefer1974general` (10.1214/aos/1176342810), `pukelsheim2006optimal` (10.1137/1.9780898719109), `pronzato2003removing` (10.1016/S0167-7152(03)00081-6), `harman2007improvements` (10.1016/j.spl.2006.05.014), `fiacco1976sensitivity` (10.1007/BF01580677; added `number = {1}` to `references.bib`), `robinson1980strongly` (10.1287/moor.5.1.43), `jittorntrum1984solution` (10.1007/BFb0121215), `shapiro1988perturbation` (10.1007/BF01443623), `bonnans2000perturbation` (10.1007/978-1-4612-1394-9), `dontchev2009implicit` (10.1007/978-0-387-87821-8).
- **Caveat:** Internal theorem/page numbers of the 4 paywalled references (`robinson1980strongly`, `jittorntrum1984solution`, `shapiro1988perturbation`, `bonnans2000perturbation`) are `NOT_VERIFIED` and are omitted from all text.

## 5. Final-Review Table (Base SHA `3c7bb616`; Head SHA in PR `ENGINEER_HANDOFF`)
| Item | Status | Location | Summary |
|---|---|---|---|
| O1 | PASS | `submission/main.tex:62-119` | Full proofs of Theorem `thm:cert` (incl. Remark `rem:full-col-rank`) and Proposition `prop:counterexample`. |
| O2 | PASS | `submission/main.tex:48,123-124` | Classical sensitivity cited without theorem numbers; §278(c),(d) condensed to brief caveat. |
| O3 | PASS | `submission/main.tex:46` | Dedicated paragraph distinguishing Pronzato (2003) / Harman & Pronzato (2007) from Theorem `thm:cert`. |
| O4 | PASS | `submission/main.tex:60,147`; `main.tex:40-41` | Grep verified; no speed/scaling/machine-proof claim; audit-scoped novelty wording. |
| O5 | PASS | `submission/main.tex:126-144` | Table `tab:implicit-vs-unrolled` and degenerate-test summary copied with `% src:` lines; no new numbers. |
| O6 | PASS | `submission/{CHECKLIST,REPRODUCIBILITY,HUMAN_GATE,cover_letter_draft}.md` | Dated 2026-12-28 UTC ORL/Elsevier checks, AI policy, DOI audit, and human-gate provenance. |
