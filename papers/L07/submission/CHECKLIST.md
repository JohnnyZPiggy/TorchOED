# Submission Checklist — L07 (*Journal of Statistical Planning and Inference*)

## 1. Journal & Formatting Checks (checked 2026-12-27 UTC)
- **Journal:** *Journal of Statistical Planning and Inference* (Elsevier; full concise research paper).
- **Guide for Authors URL:** https://www.sciencedirect.com/journal/journal-of-statistical-planning-and-inference/publish/guide-for-authors (checked 2026-12-27 UTC).
- **Limits stated in Guide for Authors:**
  - **Length:** Concise, well-structured full-length research papers (no rigid fixed published-page cap for full articles, unlike Letters; solver engineering and low-precision scans kept in the companion full technical version `papers/L07/main.tex` as supplementary material).
  - **Abstract:** Concise single paragraph (≤ 250 words).
  - **Highlights:** Mandatory; 3–5 bullet points (max 85 characters including spaces per bullet). Draft highlights:
    - *Enclosed-normalizer certificates bound maximin D/A/I efficiency ratios.*
    - *Safe screening eliminates suboptimal candidates at any positive gap.*
    - *A kappa-free leverage rule screens maximin A/I without condition numbers.*
    - *Binary64 envelopes certify full-set m=10^6 ratios above 1-1e-6 on CPU.*
  - **Keywords:** 4–6 keywords (6 included in `submission/main.tex`).
- **LaTeX class:** `elsarticle` (`\documentclass[preprint,12pt]{elsarticle}`, `\bibliographystyle{elsarticle-num}`).
- **Measured page counts:**
  - `papers/L07/submission/main.pdf` (`[preprint,12pt]`): **11 pages** (0 undefined refs/citations, 0 overfull boxes > 5pt).
  - Full technical version `papers/L07/main.pdf`: **17 pages** (0 undefined refs/citations; supplementary material).

## 2. Publication Route & Generative-AI Policy (checked 2026-12-27 UTC)
- **APC / Subscription route:** Hybrid journal offering traditional subscription publishing (no APC) or optional Gold Open Access (indicative list APC ~USD 3,230 excluding taxes and institutional/transformative agreements; `[HUMAN: verify exact current fee/waiver on ScienceDirect at acceptance]`).
- **Elsevier Generative-AI Policy URL:** https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals (checked 2026-12-27 UTC).
- **Policy summary:** AI tools cannot be listed as authors; substantive use in manuscript preparation must be disclosed in a dedicated section before references, and human authors must review, edit, and take full responsibility. Draft disclosure with `[HUMAN: ...]` blanks is included in both `main.tex` and `submission/main.tex` without claiming human verification has occurred.

## 3. arXiv-Readiness Checklist (do not upload or archive into repo)
- **Files to bundle (full technical version):** `papers/L07/main.tex`, `papers/L07/references.bib`, `papers/L07/figures/fig1_cert_gap.csv`, `papers/L07/figures/fig2_screen_ratios.csv` (and compiled `.bbl` if required by arXiv).
- **Archive command (run outside repo):** `tar -czf l07_arxiv.tar.gz -C papers/L07 main.tex references.bib figures/*.csv`
- **arXiv license choice:** `[HUMAN: select CC BY 4.0 / arXiv non-exclusive license]`

## 4. Data & Code Availability Draft
All scripts, frozen S1 inputs (`benchmarks/s1/cases.py`), gate verifications (`docs/P3_GATE.md`), committed `Fraction` oracle tests (`tests/test_maximin_*.py`), and merged reports (`reports/l07-fullset-audit/`, `reports/s1-*`) are publicly available at https://github.com/JohnnyZPiggy/TorchOED at evidence cutoff `f50c806d` and M6 revision `f8d60159` (base of this package `a5cde79f`).

## 5. Human-Only Decisions (M7 Gate — #2399)
- Author list, author order, corresponding author, affiliations, CRediT
- Competing interests and funding declarations
- Final wording of the generative-AI declaration and confirmation of human verification
- License choice (arXiv and journal), subscription vs. OA route, and any fees
- Promotion from M6 to M7, arXiv posting, and formal journal submission

## 6. Final-Review Items (#2399)
- **Base SHA:** `a5cde79f` (head SHA recorded in PR `ENGINEER_HANDOFF`).

| Item | Status | Location | Note |
|---|---|---|---|
| J1 (`thm:screen-a`) | PASS | `main.tex:168`; `submission/main.tex:105` | Stated $0 < L_k \le \lambda_{\min}(M_k)$ explicitly; kept `thm:screen-i` L181. |
| J2 (rounding remark) | PASS | `main.tex:133`; `submission/main.tex:84` | Renamed undefined $r$ to $\rho_n \ge \varepsilon$ and matched `docs/P3_GATE.md` §165 L234–L236 verbatim. |
| J3 (binary64 assumptions) | PASS | `main.tex:44,51,421,467`; `submission/main.tex:44,56,154,250` | Stated conditional status in abstract/intro/conclusion; cited exact reduction depth $d = 15 + (q-1).\texttt{bit\_length()}$ (`robust.py:531-562`). |
| J4 (independent oracles) | PASS | `main.tex:128,447`; `submission/main.tex:80` | Cited committed `Fraction`/`mpmath` oracle test paths and names for §165, §315, §317, §322, §311, §323. |
| J5 (scope & adverse) | PASS | `main.tex:300,540-543`; `submission/main.tex:163` | Added PyTorch `2.14.1+cu130` & Python 3.13.18 to Table `tab:cert-ratios` caption; removed "(faster)" parentheticals in Table `tab:l03`; kept all 7 negative results. |
| J6 (contribution) | PASS | `main.tex:49,414`; `submission/main.tex:54,248` | Explicitly framed multi-scenario / enclosed-normalizer contribution vs Pronzato (2003), Harman & Pronzato (2007), etc. |
| J7 (JSPI package) | PASS | `papers/L07/submission/{main.tex,main.pdf,cover_letter_draft.md,CHECKLIST.md}` | JSPI `elsarticle` package (11 pp preprint, 0 undef refs, 0 overfull > 5pt); GPU/f32 engineering referenced in full version. |
