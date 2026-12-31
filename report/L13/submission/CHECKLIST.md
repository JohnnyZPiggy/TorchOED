# Submission Checklist — L13 (*Statistics & Probability Letters*)

## 1. Journal & Formatting Checks (checked 2026-12-29 UTC)
- **Journal:** *Statistics & Probability Letters* (Elsevier; Letter). Distinct from L11 (also prepared for SPL): no shared claim, no companion cross-reference.
- **Guide for Authors URL:** https://www.sciencedirect.com/journal/statistics-and-probability-letters/publish/guide-for-authors (checked 2026-12-29 UTC).
- **Limits stated in Guide for Authors:**
  - **Length:** strictly limited to **6 published journal pages** (approx. 13 double-spaced typed pages), including references, figures, and tables.
  - **Abstract:** concise single paragraph (150–250 words; 174 words in `submission/main.tex`).
  - **Keywords:** up to 6 keywords (6 included in `submission/main.tex`).
  - **Highlights:** mandatory; 3–5 bullets, ≤ 85 characters each (no claim stronger than the paper):
    - *Three-node chain shows causal effect Bayes risk -R(n) is not submodular.* (72 chars)
    - *Single-edge observational/interventional model shows -R(n) is not supermodular.* (79 chars)
    - *Exact rational path-incidence moments yield a genie lower bound B(n) <= R(n).* (77 chars)
    - *Convex simplex program and exact-arithmetic certificate lower-bound min R(n).* (77 chars)
- **LaTeX class:** `elsarticle` (`\documentclass[preprint,12pt]{elsarticle}`, `\bibliographystyle{elsarticle-num}`).
- **Measured page counts:**
  - `papers/L13/submission/main.pdf` (`[preprint,12pt]`): **9 pages** (0 undefined refs/citations, 0 overfull boxes > 5pt).
  - Published-page estimate (`[final,5p,times,twocolumn]` test build): **4 pages** (≤ 6 journal pages limit, incl. references and Table 1; 0 undefined).
  - Full technical version `papers/L13/main.pdf`: **9 pages** (0 undefined refs/citations, 0 overfull boxes > 5pt; supplementary technical version).

## 2. Publication Route, Preprint & Generative-AI Policy (checked 2026-12-29 UTC)
- **APC / Subscription route:** Hybrid journal (checked https://www.sciencedirect.com/journal/statistics-and-probability-letters on 2026-12-29 UTC). **Preferred:** traditional subscription route (no mandatory APC). Optional Gold Open Access requires an APC (`[HUMAN: check current APC on the journal's open-access page]`); institutional agreements/waivers may apply.
- **Preprint / arXiv policy:** Elsevier permits posting unreviewed preprints on arXiv prior to or during submission and updating with the Accepted Manuscript (not the publisher PDF) after acceptance, linking via DOI.
- **Generative-AI policy:** Checked https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals on 2026-12-29 UTC. Brief quote: *"During the preparation of this work, the author(s) used [NAME OF TOOL / SERVICE] in order to [REASON]. After using this tool/service, the author(s) reviewed and edited the content as needed and take(s) full responsibility for the content of the published article."* Draft disclosure with `[HUMAN: ...]` blanks included in `submission/main.tex`.

## 3. arXiv-Readiness Checklist (do not upload or archive into repo)
- **Files (full technical version):** `papers/L13/main.tex`, `papers/L13/references.bib` (plus `.bbl` if required).
- **Archive command (run outside repo):** `tar -czf l13_arxiv.tar.gz -C papers/L13 main.tex references.bib`
- **arXiv licence:** `[HUMAN: select CC BY 4.0 / arXiv non-exclusive licence]`

## 4. References Check (14 entries cited by `submission/main.tex`; verified via Crossref DOI & arXiv APIs, checked 2026-12-28/29 UTC)
- **Crossref DOI (10):** `gelman2013bayesian`, `bernardo1994bayesian`, `chaloner1995bayesian`, `ryan2016review` (vol. 84(1), pp. 128–154), `rainforth2024modern` (vol. 39(1), pp. 100–114), `pearl2009causality`, `henckel2022graphical`, `last2017lectures`, `pensar2020bayesian`, `gill1995applications`.
- **arXiv API (4):** `ghassami2018budgeted` (1709.03625), `agrawal2019abcd` (1902.10347), `das2011submodular` (1102.3975), `bian2017guarantees` (1703.02100).

## 5. Final-Review Table (Merged `main` `ecb8040a`; Head SHA in PR `ENGINEER_HANDOFF`)
| Item | Status | Location | Summary |
|---|---|---|---|
| K0 | PASS | `docs/P16_GATE.md` (commit `1240b08`) | Byte-identical §280(h) inserted (`SHA-256 a1295257...88d`), committed alone first. |
| K1 | PASS | `main.tex:103-111`; `submission/main.tex:64-78` | In-model §280(h) single-edge example (`0.344320`, `0.194224`, pointwise inequality, two different models). |
| K2 | PASS | `main.tex:34,41,43,48`; `submission/main.tex:32,45,47`; `CHECKLIST.md:11-12` | Every abstract/intro/positioning/highlight sentence separates chain (non-submodular) and single-edge (non-supermodular). |
| K3 | PASS | `main.tex` & `submission/main.tex` | Kept known-DAG/known-noise scope, nonadaptive units, genie bound ≠ minimiser guarantee, classical attributions, no submodularity-ratio claim, P16-C1/C2 negative result. |
| K4′ | PASS | `submission/{main.tex,main.pdf,CHECKLIST,REPRODUCIBILITY,HUMAN_GATE,cover_letter_draft}.md` | SPL `elsarticle` Letter package: 9 pp `[preprint,12pt]`, **4 pp** `[final,5p,times,twocolumn]` (≤ 6 pp limit), 0 undef, 0 overfull > 5pt, distinct from L11. |
