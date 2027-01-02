# Provenance, Blocker Analysis, and Journal-Fit Audit — L15 (`report/L15/revised/`)

**Outcome:** **BLOCKED-with-draft** (compact *Pattern Recognition Letters*-style technical report compiled with `elsarticle.cls`; all originals in `report/L15/` preserved byte-identical).
**Provisional profile:** *Pattern Recognition Letters* (PRL; Elsevier, ScienceDirect; hybrid journal, subscription route without mandatory APC). This is an internal editorial revision inside the repository, **not** a submission, venue commitment, M7 promotion, authorship decision, arXiv posting, or editor contact.

---

## Blocker (why BLOCKED-with-draft)

Three concrete missing-evidence blockers (matching `docs/PAPER_PIPELINE.md` row L15 at M1 and `report/L15/AUDIT.md` verdicts `PARTIAL` for H1 and `UNCLEAR` for H2) prevent a defensible standalone paper from the merged evidence at `58e1aeb470dace46cf84c7db9789c9973fe794d0`:

1. **BANKING77-only `v_opt` evidence (and still below `random`):** `v_opt` (PR #1865, `31a6063d`) has been measured on only one dataset and backbone (BANKING77 under `SmolLM2-135M`). Although it reduces the `logdet` deficit (`0.2802` vs `0.1679` at $k=500$, $+11.2\text{ pp}$; `0.6036` vs `0.5240` at $k=2{,}000$, $+8.0\text{ pp}$), it still trails uniform `random` (`0.4985` / `0.7258`; $-21.8\text{ pp}$ / $-12.2\text{ pp}$) and retains high-norm selection (`rel \|\mathbf{x}\|^2 = 2.968\times$ / $2.309\times$). CLINC150, other datasets, second backbones, and downstream target matrices $B$ distinct from pool covariance are all `NOT_RUN`.
2. **No modern task-aware baselines:** Direct comparisons against BAIT, CRAIG, GRAD-MATCH, GLISTER, bilevel coresets, and LESS/influence are `NOT_RUN`.
3. **Large-scale certified stopping (`H2`) is `NOT_RUN`:** Classical directional-derivative bounds are known (Kiefer & Wolfowitz 1960; Kiefer 1974; Pukelsheim 2006) and `docs/P10_GATE.md` §219(a) proves the small-scale convexity / Frank–Wolfe certificate for $\Phi_V$, but a certified equivalence-theorem stopping rule with floating-point error certification at $m = 10^5$–$10^6$ is `NOT_RUN`.

---

## 1. Step 1 — Journal-Fit Audit (checked 2027-01-02 UTC)

- **Journal:** *Pattern Recognition Letters* (PRL; Elsevier, ScienceDirect).
- **Official URLs:**
  - Journal homepage / Aims & Scope: https://www.sciencedirect.com/journal/pattern-recognition-letters
  - Guide for Authors: https://www.sciencedirect.com/journal/pattern-recognition-letters/publish/guide-for-authors
  - Open Access Options: https://www.sciencedirect.com/journal/pattern-recognition-letters/publish/open-access-options
  - Elsevier LaTeX instructions: https://www.elsevier.com/latex
  - Elsevier Generative AI Policy for Journals: https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals
  - Elsevier Article Sharing / Preprint Policy: https://www.elsevier.com/about/policies-and-standards/sharing
- **Date checked:** 2027-01-02 UTC.
- **Article type:** Short research letter (compact technical report format here due to BLOCKED-with-draft).
- **Length limit:** PRL standard cap is **≤ 7 published two-column journal pages** (this preprint draft is **6 pages** in `[preprint,12pt]`, corresponding to ~3–4 published pages).
- **Abstract / Highlights / Keywords rules:** Abstract ≤ 250 words (measured: 158 words); 5 keywords included; Highlights (3–5 bullets, ≤ 85 chars) required separately at submission.
- **LaTeX template / class:** `elsarticle.cls` (`\documentclass[preprint,12pt]{elsarticle}`, `\bibliographystyle{elsarticle-num}`, pointing unchanged to `../references.bib`, 12/12 verified entries cited).
- **Preprint / Generative-AI / Open-access policies:** Elsevier permits prior preprint/repository posting with disclosure; AI tools cannot be authors and substantive use must be disclosed before references without attesting human review; hybrid journal with **no mandatory APC** on the traditional subscription route.

---

## 2. Basis and Evidence Cut-Off

- **Base `main` SHA:** `58e1aeb470dace46cf84c7db9789c9973fe794d0`
- **Basis files (all originals in `report/L15/` kept byte-identical):**
  - `report/L15/README.md` — git blob `2e48e8e38a14c9e705afb71aa0bdca85ed625eeb`
  - `report/L15/AUDIT.md` — git blob `9ce8be7f24fa206e1a20e994dcd420319e8244a4`
  - `report/L15/references.bib` — git blob `93a060d4ed26873c504ec539b6cafafa300927a3`
- **Merged evidence cited (exact PR titles and merge SHAs):**
  - PR #1816 (`9c5e12a2`): *bench(p14): protocol v2 linear-probe head for BANKING77 benchmark (#1805)* — `reports/p14-w87/`
  - PR #1848 (`59cede7f`): *bench(p14): unsupervised cluster-quota logdet selection on BANKING77 v2 (#1839)* — `reports/p14-w87-groups/summary.md`, `docs/P14_GATE.md` §259
  - PR #1865 (`31a6063d`): *bench(p14): V-optimal selection (§219) on frozen BANKING77 protocol v2 (#1854)* — `reports/p14-w87-v/summary.md`, `docs/P10_GATE.md` §219
  - PR #2024 (`a6169580`): *bench(s,rq1): BANKING77 and CLINC150 coverage and leverage diagnostics (#2013)* — `reports/s-rq1-diagnostics/summary.md`
  - PR #2033 (`b37ba0a0`): *bench(s,rq1): gate §287 and class-quota logdet vs stratified random (#2027)* — `reports/s-rq1-stratified/summary.md`, `docs/P14_GATE.md` §287

---

## 3. Build, Pairing, and Digests

- **Build command (in `report/L15/revised/`):** `pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex`
- **Engine version:** `MiKTeX-pdfTeX 4.21 (MiKTeX 25.4)`.
- **Build diagnostics:** 0 warnings, 0 undefined or multiply-defined references/citations, 0 overfull `\hbox`.
- **Page count:** **6 pages** (`[preprint,12pt]`).
- **File digests (committed LF blobs, verified via `git show HEAD:<path>`):**
  - `report/L15/revised/main.tex`: `bd505e8c6d50730c982570106b16491b0116883cfb109374e7d4d4d79442cba9` (11,894 bytes)
  - `report/L15/revised/main.pdf`: `039829fecf5677707e56c43bb3ca2188f63bbc8f91c08dc2a59c07291110a53f` (400,533 bytes, 6 pages)

---

## 4. Claim Table (`report/L15/README.md` + `report/L15/AUDIT.md` → `revised/main.tex`)

| Candidate Claim | `AUDIT.md` Verdict | Location in `revised/main.tex` | Evidence Class |
|---|---|---|---|
| **H1:** Task-targeted criterion (`v_opt`) reduces the L14 failure gap on frozen embedding probes | `PARTIAL` (criterion known; BANKING77-only, still below `random`; CLINC150/backbones/baselines `NOT_RUN`) | §1 (`sec:intro`), §2 (Table 1), §3 (`sec:limitations`) | Merged measurements (#1816, #1848, #1865, #2024, #2033) + `NOT_RUN` disclosures |
| **H2:** Certified equivalence-theorem stopping rule at scale ($m = 10^5$–$10^6$) | `UNCLEAR` (approximate-design theory known; small-scale §219(a) proved; large-scale `NOT_RUN`) | §2 (`prop:vopt`, `rem:nonclaim`, Table 1), §3 (`sec:limitations`) | PROVED small-scale gate (`P10_GATE` §219(a), #1865) + `NOT_RUN` at scale |
| **Literature (12 verified works)** | 12 verified DOIs/PMLR/arXiv, 0 `NOT_VERIFIED` | §1 (`sec:intro`), References (12/12 cited) | Literature |

---

## 5. Open `[HUMAN: ...]` Items

- `[HUMAN: decide whether L15 remains deferred/blocked or receives M2–M4 multi-dataset/baseline/stopping work]`
- `[HUMAN: author names, affiliations, CRediT, funding, competing interests, Highlights file]`
- `[HUMAN: confirm AI model versions, human review, editing, and full responsibility in the Generative-AI declaration]`
