# Submission Checklist — L13 (*Journal of Statistical Planning and Inference*)

## 1. Journal & Formatting Checks (checked 2026-12-28 UTC)
- **Journal:** *Journal of Statistical Planning and Inference* (Elsevier; research article). Distinct from L07 (no shared claim, no cross-reference as a companion paper).
- **Guide for Authors URL:** https://www.sciencedirect.com/journal/journal-of-statistical-planning-and-inference/publish/guide-for-authors (checked 2026-12-28 UTC).
- **Limits stated in Guide for Authors:**
  - **Length:** Concise, well-structured research article (no fixed Letter page cap).
  - **Abstract:** ≤ 250 words; unstructured, standalone.
  - **Keywords:** 1–7 keywords (6 included in `submission/main.tex`).
  - **Highlights:** Mandatory; 3–5 bullets, ≤ 85 characters each (no claim stronger than the paper):
    - *Three-node chain shows causal effect Bayes risk -R(n) is not submodular.*
    - *Single-edge observational/interventional model shows -R(n) is not supermodular.*
    - *Exact rational path-incidence moments yield a genie lower bound B(n) <= R(n).*
    - *Convex simplex program and exact-arithmetic certificate lower-bound min R(n).*
- **LaTeX class:** `elsarticle` (`\documentclass[preprint,12pt]{elsarticle}`, `\bibliographystyle{elsarticle-num}`).
- **Measured page counts:**
  - `papers/L13/submission/main.pdf` (`[preprint,12pt]`): **11 pages** (0 undefined refs/citations, 0 overfull boxes > 5pt).
  - Full technical version `papers/L13/main.pdf`: **9 pages** (0 undefined refs/citations, 0 overfull boxes > 5pt; supplementary/technical version).

## 2. Publication Route, Preprint & Generative-AI Policy (checked 2026-12-28 UTC)
- **APC / Subscription route:** Hybrid journal (checked https://www.sciencedirect.com/journal/journal-of-statistical-planning-and-inference on 2026-12-28 UTC). **Preferred:** traditional subscription route (no mandatory APC). Optional Gold Open Access requires an APC (`[HUMAN: check current APC amount on the journal's open-access page]`); institutional agreements/waivers may apply.
- **Preprint / arXiv policy:** Elsevier permits posting unreviewed preprints on arXiv prior to or during submission and updating with the Accepted Manuscript (not the publisher PDF) after acceptance, linking via DOI.
- **Generative-AI policy:** Checked https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals on 2026-12-28 UTC. Brief quote: *"During the preparation of this work, the author(s) used [NAME OF TOOL / SERVICE] in order to [REASON]. After using this tool/service, the author(s) reviewed and edited the content as needed and take(s) full responsibility for the content of the published article."* Draft disclosure with `[HUMAN: ...]` blanks included in `submission/main.tex`.

## 3. arXiv-Readiness Checklist (do not upload or archive into repo)
- **Files (full technical version):** `papers/L13/main.tex`, `papers/L13/references.bib` (plus `.bbl` if required).
- **Archive command (run outside repo):** `tar -czf l13_arxiv.tar.gz -C papers/L13 main.tex references.bib`
- **arXiv licence:** `[HUMAN: select CC BY 4.0 / arXiv non-exclusive licence]`

## 4. References Check (checked 2026-12-28 UTC via Crossref DOI & arXiv APIs)
All 19 entries in `papers/L13/references.bib` (all cited by `submission/main.tex`) resolved on 2026-12-28 UTC:
- **Crossref DOI (11):** `gelman2013bayesian`, `bernardo1994bayesian`, `chaloner1995bayesian`, `ryan2016review` (added vol. 84(1), pp. 128–154), `rainforth2024modern` (added vol. 39(1), pp. 100–114), `pearl2009causality`, `henckel2022graphical`, `hauser2014two`, `last2017lectures`, `pensar2020bayesian`, `gill1995applications`.
- **arXiv API (8):** `ghassami2018budgeted` (1709.03625), `agrawal2019abcd` (1902.10347), `tigas2022interventions` (2203.02016), `toth2022active` (2206.02063), `aglietti2020causal` (2005.11741), `sussex2023model` (2211.10257), `das2011submodular` (1102.3975), `bian2017guarantees` (1703.02100).

## 5. Final-Review Table (Base SHA `3c7bb616`; Head SHA in PR `ENGINEER_HANDOFF`)
| Item | Status | Location | Summary |
|---|---|---|---|
| K0 | PASS | `docs/P16_GATE.md` (commit `1240b08`) | Byte-identical §280(h) inserted (`SHA-256 a1295257...88d`), committed alone first. |
| K1 | PASS | `main.tex:103-111`; `submission/main.tex:116-127` | Replaced deterministic-precision example with in-model §280(h) example (`0.344320`, `0.194224`, pointwise inequality, two different models). |
| K2 | PASS | `main.tex:34,41,43,48`; `submission/main.tex:33,53,58`; `CHECKLIST.md:11-12` | Every abstract/intro/positioning/highlight sentence separates chain (non-submodular) and single-edge (non-supermodular). |
| K3 | PASS | `main.tex` & `submission/main.tex` | Kept known-DAG/known-noise scope, nonadaptive units, genie bound ≠ minimiser guarantee, classical attributions, Remark `rem:nig-agreement`. |
| K4 | PASS | `submission/{main.tex,main.pdf,CHECKLIST,REPRODUCIBILITY,HUMAN_GATE,cover_letter_draft}.md` | JSPI `elsarticle` package complete with dated 2026-12-28 UTC checks, distinct from L07. |
