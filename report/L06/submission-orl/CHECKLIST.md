# Submission Checklist — L06 (*Operations Research Letters*)

## 1. Journal & Formatting Checks (basis: `papers/L06/AUDIT.md` §6, checked 2026-12-30 UTC)
- **Journal:** *Operations Research Letters* (Elsevier; short methodological article). Distinct from L01 and L07 (also prepared for ORL): no shared theorem and no statement is a special case of another. Full technical draft (`papers/L06/main.tex`) is preserved byte-unchanged.
- **Guide for Authors URL:** https://www.sciencedirect.com/journal/operations-research-letters/publish/guide-for-authors (checked 2026-12-30 UTC).
- **Limits stated in Guide for Authors:**
  - **Length:** strictly **≤ 8 published journal pages**; lengthy proofs and supplementary material may be placed in an online appendix.
  - **Abstract:** concise standalone paragraph (≤ 250 words; 214 words in `submission-orl/main.tex`; no undefined acronyms).
  - **Keywords:** 3–6 keywords (5 included in `submission-orl/main.tex`).
  - **Highlights:** mandatory; 3–5 bullets, ≤ 85 characters each including spaces (no claim stronger than the paper):
    - *Explicit tangent-dual lower bound on continuous-box standardized A-efficiency.* (78 chars)
    - *Valid for any symmetric tangent dual over all candidates; fails closed safely.* (78 chars)
    - *Local O(R^2) envelope cancellation at regular exact centre A-optimal designs.* (77 chars)
    - *Optional C^3 cubic-remainder refinement; exact diagonal and 1-D MM illustrations.* (81 chars)
- **LaTeX class:** `elsarticle` (`\documentclass[preprint,12pt]{elsarticle}`, `\bibliographystyle{elsarticle-num}`).
- **Theorem identity check:** Verified by script diff of all 9 theorem-like environments (`lem:duality`, `prop:num`, `prop:fixedz`, `ex:diag`, `def:tangent`, `thm:bound`, `thm:order`, `rem:proxy`, `thm:cubic`) against `papers/L06/main.tex`: **0 differences (byte-identical)**.
- **Measured page counts:**
  - `papers/L06/submission-orl/main.pdf` (`[preprint,12pt]`): **14 pages** (0 undefined refs/citations).
  - Published-page estimate (`[final,5p,times,twocolumn]` test build): **6 pages** (≤ 8 journal-page limit; 0 undefined refs/citations).
  - Full technical version `papers/L06/main.pdf`: **8 pages** (unchanged).

## 2. Publication Route, Preprint & Generative-AI Policy (checked 2026-12-30 UTC)
- **APC / Subscription route:** Hybrid journal (checked https://www.sciencedirect.com/journal/operations-research-letters on 2026-12-30 UTC). **Preferred:** traditional subscription route (no mandatory APC). Optional Gold Open Access requires an APC (`[HUMAN: check current APC on the journal's open-access page if OA chosen]`); institutional agreements/waivers may apply.
- **Preprint / arXiv policy:** Checked https://www.elsevier.com/about/policies-and-standards/sharing on 2026-12-30 UTC. Unreviewed preprints (e.g. arXiv) may be shared anywhere at any time, with disclosure on submission and DOI link to the published article upon publication.
- **Generative-AI policy:** Checked https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals on 2026-12-30 UTC. Permitted for language/readability/drafting with full human accountability and a mandatory disclosure statement placed before the references; AI cannot be listed as an author. Draft disclosure with `[HUMAN: ...]` blanks included in `submission-orl/main.tex`.

## 3. arXiv-Readiness Checklist (do not upload or archive into repo)
- **Files (full technical version):** `papers/L06/main.tex`, `papers/L06/references.bib` (plus `.bbl` if required).
- **Archive command (run outside repo):** `tar -czf l06_arxiv.tar.gz -C papers/L06 main.tex references.bib`
- **arXiv licence:** `[HUMAN: select CC BY 4.0 / arXiv non-exclusive licence]`

## 4. References Check (16 entries cited by `submission-orl/main.tex`; verified in `papers/L06/AUDIT.md` §1)
All 16 entries in `papers/L06/references.bib` are cited by `submission-orl/main.tex` and verified via Crossref / DOI resolver / publisher metadata (paywalled full texts not read; logged 2026-12-29–30 UTC in `papers/L06/AUDIT.md` §1):
`melas2005functional` (`10.1016/j.jspi.2004.06.017`), `melas2006functional` (`10.1007/0-387-31610-8`), `melas2007taylor` (`10.1016/j.jspi.2005.05.006`), `duarte2018algorithm` (`10.1016/j.csda.2017.09.008`), `dette1997standardized` (`10.1111/1467-9868.00056`), `dette2006maximin` (`10.1016/j.jspi.2005.06.006`), `dette2007maximin` (*Statistica Sinica* 17(2), 463–480; no Crossref DOI), `duarte2014sip` (`10.1007/s11222-013-9420-6`), `pronzato1988robust` (`10.1016/0025-5564(88)90097-1`), `pukelsheim2006optimal` (`10.1137/1.9780898719109`), `blankenship1976infinitely` (`10.1007/BF00934096`), `mitsos2011global` (`10.1080/02331934.2010.527970`), `djelassi2021recent` (`10.1016/j.ejco.2021.100006`), `fiacco1976sensitivity` (`10.1007/BF01580677`), `danskin1967theory` (Springer 1967; no DOI), `milgrom2002envelope` (`10.1111/1468-0262.00296`).
