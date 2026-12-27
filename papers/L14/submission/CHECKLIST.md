# Submission Checklist — L14 (*Pattern Recognition Letters*)

## 1. Journal & Formatting Checks (checked 2026-12-27 UTC)
- **Journal:** *Pattern Recognition Letters* (Elsevier; double-column Letter).
- **Guide for Authors URL:** https://www.sciencedirect.com/journal/pattern-recognition-letters/publish/guide-for-authors (checked 2026-12-27 UTC).
- **Limits stated in Guide for Authors:**
  - **Length:** strictly **≤ 7 published double-column pages**, including title, abstract, text, figures, tables, and references.
  - **Abstract:** concise single paragraph.
  - **Highlights:** mandatory, uploaded separately (`papers/L14/submission/highlights.txt`); 3–5 bullet points, **≤ 85 characters including spaces** per bullet (measured: 81, 84, 80, 83 chars).
  - **Keywords:** 4–6 keywords (6 included in `submission/main.tex`).
  - **Institutional email & Confirmation of Authorship:** PRL requires an institutional email address for the corresponding author and a signed *Confirmation of Authorship* form (`[HUMAN: do not assume affiliations; complete before submission]`).
- **LaTeX class:** `elsarticle` (`\documentclass[final,5p,times,twocolumn]{elsarticle}`, `\bibliographystyle{elsarticle-num}`).
- **Measured page counts:**
  - `papers/L14/submission/main.pdf` (`[final,5p,times,twocolumn]`): **4 pages** (≤ 7-page PRL limit; 0 undefined refs/citations, 0 overfull boxes > 5pt).
  - Full technical version `papers/L14/main.pdf`: **15 pages** (0 undefined refs/citations, 0 overfull boxes > 5pt; supplementary material).

## 2. Publication Route & Generative-AI Policy (checked 2026-12-27 UTC)
- **APC / Subscription route:** Hybrid journal offering traditional subscription publishing (no APC) or optional Gold Open Access (`[HUMAN: check the current APC on the journal's open-access page]`).
- **Elsevier Generative-AI Policy URL:** https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals (checked 2026-12-27 UTC).
- **Policy summary:** AI tools cannot be listed as authors; substantive use in manuscript preparation must be disclosed in a dedicated section before references, and human authors must review, edit, and take full responsibility. Draft disclosure with `[HUMAN: ...]` blanks is included in both `main.tex` and `submission/main.tex` without claiming human verification has occurred.

## 3. arXiv-Readiness Checklist (do not upload or archive into repo)
- **Files to bundle (full technical version):** `papers/L14/main.tex`, `papers/L14/references.bib`, `papers/L14/figures/fig1_*.csv`, `papers/L14/figures/fig2_*.csv`, `papers/L14/figures/fig3_*.csv` (and compiled `.bbl` if required by arXiv).
- **Archive command (run outside repo):** `tar -czf l14_arxiv.tar.gz -C papers/L14 main.tex references.bib figures/*.csv`
- **arXiv license choice:** `[HUMAN: select CC BY 4.0 / arXiv non-exclusive license]`

## 4. Data & Code Availability Draft
All scripts (`benchmarks/p14/`, `reports/l14-alpha-sensitivity/run.py`), gate verifications (`docs/P14_GATE.md` §287), and merged reports (`reports/p14-w87*`, `reports/s-rq1-*`, `reports/l14-alpha-sensitivity/`) are publicly available at https://github.com/JohnnyZPiggy/TorchOED at evidence cutoff `f50c806d`, M6 revision `903ce49c`, and base `a5cde79f`.

## 5. PRL Confirmation of Authorship Checklist (`[HUMAN]` blanks)
- `[ ]` **Corresponding author & institutional email:** `[HUMAN: name, institution, institutional email]`
- `[ ]` **Originality & non-concurrent submission:** `[HUMAN: confirm work is original and not under review elsewhere]`
- `[ ]` **Preprint / conference disclosure:** `[HUMAN: disclose any arXiv posting or conference presentation per PRL policy]`
- `[ ]` **Permissions & integrity:** `[HUMAN: confirm all text/figures are original or permitted]`
- `[ ]` **All-author approval & signature:** `[HUMAN: confirm all listed authors contributed and approved final version; sign & date]`

## 6. Human-Only Decisions (M7 Gate — #2399)
- Author list, author order, corresponding author, affiliations, institutional email, CRediT
- Competing interests, funding, and signed PRL Confirmation of Authorship
- Final wording of generative-AI declaration and confirmation of human verification
- License choice (arXiv and journal), subscription vs. OA route, and any fees
- Promotion from M6 to M7, arXiv posting, and formal journal submission

## 7. Final-Review Items & Metadata Verification (#2399)
- **Ghose & Nguyen (2024) (checked 2026-12-27 UTC):** https://aclanthology.org/2024.emnlp-main.1240/ (DOI `10.18653/v1/2024.emnlp-main.1240`) — Abhishek Ghose & Emma Thuong Nguyen, "On the Fragility of Active Learners for Text Classification", EMNLP 2024, pp. 22217–22233.
- **Yuan, Lin & Boyd-Graber (2020) (checked 2026-12-27 UTC):** https://aclanthology.org/2020.emnlp-main.637/ (DOI `10.18653/v1/2020.emnlp-main.637`) — Michelle Yuan, Hsuan-Tien Lin & Jordan Boyd-Graber, "Cold-start Active Learning through Self-supervised Language Modeling", EMNLP 2020, pp. 7935–7948.
- **Base SHA:** `a5cde79f` (head SHA recorded in PR `ENGINEER_HANDOFF`).

| Item | Status | Location | Note |
|---|---|---|---|
| P1 (positioning) | PASS | `references.bib:136-154`; `main.tex:50,492-501`; `submission/main.tex:48,242` | Verified Ghose & Nguyen (2024) and Yuan et al. (2020); positioned feature-geometry/oracle/repair/backbone contributions; no generic AL fragility claim. |
| P2 (theorem scope) | PASS | `main.tex:42,122`; `submission/main.tex:33,96` | Added $\binom{a}{k}=0$ for $a<k$ (implicit in §287(b); stated explicitly in the paper); kept pure-greedy, unchecked-assumptions, and protocol-v2 scope explicit in statement and abstract. |
| P3 (terminology/title) | PASS | `main.tex:32,50,84,498-501`; `submission/main.tex:25,48,78,242`; `README.md:1-5` | Narrowed title; labeled `logdet` as feature-geometry (log-determinant) design, distinct from classifier Fisher-information optimization. |
| P4 (fixed learner) | PASS | `main.tex:77,487`; `submission/main.tex:72,245` | Stated fixed-learner comparison (shared $\alpha$ tuned on `random` $k=2000$ seed 0) and its implications in Section 2 and Limitations. |
| P5 (bounded check) | PASS | `reports/l14-alpha-sensitivity/`; `main.tex:326`; `submission/main.tex:166` | Validation-only per-method $\alpha$ at $k=2000$ (wall 1004.6 s, CPU 3840.8 s): 8/8 SmolLM2 negative, 11/12 unchanged (12/12 negative). |
| P6 (negative results) | PASS | `main.tex:43-45,264,403,487`; `submission/main.tex:34-36,161,203,245` | Kept all negative results incl. MiniLM misses; labeled `logdet_prop` non-deployable oracle control; zero causal claims (`grep -n caus`). |
| P7 (PRL package) | PASS | `papers/L14/submission/{main.tex,main.pdf,cover_letter_draft.md,CHECKLIST.md,highlights.txt}` | PRL double-column `elsarticle` (4 pp ≤ 7 pp, 0 undef refs, 0 overfull > 5pt); highlights ≤ 85 chars; authorship confirmation checklist included. |
