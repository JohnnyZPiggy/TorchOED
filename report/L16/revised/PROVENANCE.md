# Provenance, Blocker Analysis, and Journal-Fit Audit — L16 (`report/L16/revised/`)

**Outcome:** **BLOCKED-with-draft** (compact *Statistics and Computing*-style technical report compiled with portable `article.cls`; all originals in `report/L16/` preserved byte-identical).
**Provisional profile:** *Statistics and Computing* (Springer Nature; hybrid journal, subscription route without mandatory APC). This is an internal editorial revision inside the repository, **not** a submission, venue commitment, M7 promotion, authorship decision, arXiv posting, or editor contact.

---

## Blocker (why BLOCKED-with-draft)

Two concrete blockers prevent a defensible standalone journal submission from the merged evidence at `58e1aeb470dace46cf84c7db9789c9973fe794d0`:

1. **Consolidation and full claim absorption:** `docs/PAPER_PIPELINE.md` records L16 as consolidated into L07 (`"absorbs the L16 GPU evidence as one subsection"`; `"L03 and L16 remain consolidated into L07"`). All three candidate claims in `report/L16/README.md` are already carried by `report/L07/revised/main.tex` (merged `ad8a5f10`, Table 2, with extra GPU/float32 studies in `report/L07/main.tex` Appendix C) and by the companion flagship `paper/main.pdf` (§6.2 Table 2, §6.3 Table 3, §6.4 Table 4, §6.6 Table 6) and `paper/supplement.pdf` (§S2.6, §S3):
   - **H1** (million-candidate certified solves) is covered in L18 §6.3–§6.4 and L07 Table 2.
   - **H2** (where GPUs help and lose, including S1-M2 CUDA A `82.685 s` vs 1-thread CPU `55.072 s` and negative float32/warm-start rows) is covered in L18 §6.4 and §6.6 (Table 6) and L07 Table 2.
   - **H3** (reproducible frozen S1 benchmark) is covered in L18 §6.2/§6.4 and `paper/supplement.pdf` §S3.
2. **Remaining evidence gaps for standalone systems paper:** The S1 GPU phase-split runs test only one GPU model (Tesla T4) per run (no L4/A100/H100 or multi-GPU scaling), include a pre-registered P3 MISS on S1-M2 CPU I lazy screening (`0.941×`, `220.590 s` vs `234.538 s`, PR #2314), and have no external solver baseline (e.g., `OptimalDesign` `od_REX` or SOCP) on smaller `m` (`report/L16/README.md`).

---

## 1. Step 1 — Journal-Fit Audit (checked 2027-01-02 UTC)

- **Journal:** *Statistics and Computing* (Springer Nature).
- **Official URLs:**
  - Journal homepage / Aims & Scope: https://link.springer.com/journal/11222
  - Submission Guidelines: https://link.springer.com/journal/11222/submission-guidelines
  - Open Access / Subscription Options: https://link.springer.com/journal/11222/how-to-publish-with-us
  - Springer Nature LaTeX template (`sn-jnl`): https://www.springernature.com/gp/authors/campaigns/latex-author-support
  - Springer Nature Editorial Policies (AI, Preprints): https://www.springer.com/gp/editorial-policies
- **Date checked:** 2027-01-02 UTC.
- **Article type:** Original Research Paper (compact technical report format here due to BLOCKED-with-draft).
- **Length limit:** No strict hard page ceiling (this technical draft is **5 pages**).
- **Abstract / Keywords rules:** Abstract 150–250 words (measured: 215 words); 4–6 keywords (5 included).
- **LaTeX template / class:** Portable `\documentclass[11pt]{article}` with `natbib` (`plainnat`, pointing unchanged to `../references.bib`, 15/15 verified entries cited), as `sn-jnl.cls` is not installed locally.
- **Preprint / Generative-AI / Open-access policies:** Springer Nature permits prior preprint/repository posting with disclosure; AI tools cannot be authors and substantive use must be disclosed without attesting human review; hybrid journal with **no mandatory APC** on the traditional subscription route.

---

## 2. Basis and Evidence Cut-Off

- **Base `main` SHA:** `58e1aeb470dace46cf84c7db9789c9973fe794d0`
- **Basis files (all originals in `report/L16/` kept byte-identical):**
  - `report/L16/README.md` — git blob `c8148f730c8819a5dab554503d5d92d83c6193b4`
  - `report/L16/AUDIT.md` — git blob `6443fae937b5414258942c2f385bfa51d9a103c0`
  - `report/L16/references.bib` — git blob `db212e128f28ca01d849efeb60d817c8b6829838`
- **Hardware / versions / CU recorded verbatim from merged reports:**
  - Tesla T4 (`15,360 MiB`, driver `580.82.07`), Python `3.13.18`, PyTorch `2.14.1+cu130`, CUDA `13.0`, same-host Xeon CPU (1 thread); CU: `1.24 CU` (#1965), `0.82 CU` (#1993), `0.29 CU` (#2072), `0.06 CU` (#2204), `0.40 CU` (#2229), `0.29 CU` (#2314).
- **Merged evidence cited (exact PR titles and merge SHAs):**
  - PR #774 (`d945861e`): *evidence: complete five-pair L4 rank-two curve (#748)*
  - PR #779 (`8f0ab5a0`): *evidence: corrected-source fixed-iteration scaling through 10^7 (#775)*
  - PR #1965 (`bdde8171`): *bench(p5,p11): CUDA T4 A-optimal 1e6 and float32 A search (#1945)*
  - PR #1993 (`cb1db8f7`): *bench(p11,p5): float32 cast-once D/A search on CUDA at 1e5/1e6, tol 1e-6 (#1969)*
  - PR #2072 (`8b829a54`): *bench(p3,p5): active-set maximin on CUDA at m = 10^6 (#2038)*
  - PR #2081 (`b9dceafc`): *bench(p3,p5,rq3): active-set maximin m=1e6 CUDA vs CPU phase split (#2075)*
  - PR #2097 (`08cc2f5e`): *bench(s,s1): frozen solver-level S1 cases and CPU baseline (#2086)*
  - PR #2168 (`54269a54`): *feat(p3,p5): gate §304 and certified lazy A scan (#2131)*
  - PR #2187 (`31775e4f`): *feat(p3): gates §310/§311 and certified lazy maximin skip test (#2176)*
  - PR #2200 (`58008a85`): *feat(p3): add §315 certified maximin D ratio (#2192)*
  - PR #2204 (`477172fa`): *reports(s1,p5): certified §311 lazy maximin skip GPU/CPU (#2185)*
  - PR #2229 (`0611b51a`): *reports(s1,p5): profile CUDA vs CPU maximin A/D on S1-M2 (#2211)*
  - PR #2231 (`356141db`): *feat(p3,s): certified maximin A ratio via gate §317 (#2221)*
  - PR #2274 (`c8f51a55`): *reports(p5,s): S1-M2 CUDA A outer-loop phase profile + #2238 CUDA tests (#2259)*
  - PR #2314 (`6ff243f0`): *reports(s1,p5): warm-started CUDA A profile and CPU I lazy on/off (#2287)*
  - PR #2345 (`13ce3310`): *reports(s1): S1-M2 CUDA maximin I active-set locals (#2327)*
  - PR #2352 (`8d6218b0`): *reports(s1): S1-M2 CUDA maximin I seeded rounds + §332 (#2347)*

---

## 3. Build, Pairing, and Digests

- **Build command (in `report/L16/revised/`):** `pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex`
- **Engine version:** `MiKTeX-pdfTeX 4.21 (MiKTeX 25.4)`.
- **Build diagnostics:** 0 warnings, 0 undefined or multiply-defined references/citations, 0 overfull `\hbox`.
- **Page count:** **5 pages**.
- **File digests (committed LF blobs, verified via `git show HEAD:<path>`):**
  - `report/L16/revised/main.tex`: `005dffbf6148f567808dc58298f6866504ced34f3d08f83dba747115c88be1aa` (15,643 bytes)
  - `report/L16/revised/main.pdf`: `3ea83d22f9dbed87f84c672345696c9eaf949643e6a9f15a57dc2970706d0fb6` (352,085 bytes, 5 pages)

---

## 4. Claim Table (`report/L16/README.md` + `report/L16/AUDIT.md` → `revised/main.tex`)

| Candidate Claim | `AUDIT.md` Verdict | Location in `revised/main.tex` | Evidence Class |
|---|---|---|---|
| **H1:** Million-candidate certified solves on T4/CPU in pure PyTorch float64 | `PARTIAL` (absorbed by L07 & L18 §6.3–§6.4) | §2 (`sec:protocol`), §3 (Table 1) | PROVED gates (`P5_GATE` §304, `P3_GATE` §310–§311/§315/§317) + merged measurements (#774, #779, #1965, #1993, #2072, #2204, #2345, #2352) |
| **H2:** Where GPUs help and lose (phase-split profiling, CUDA A slowdown, warm-start outer split, P3 MISS) | `PLAUSIBLY NEW` in audit, now absorbed by L07 & L18 §6.4/§6.6 | §3 (Table 1, `rem:gpu-loss`), §4 (`sec:limitations`) | Merged measurements (#1993, #2081, #2204, #2229, #2274, #2314, #2345, #2352) |
| **H3:** Reproducible frozen benchmark S1 with Linux x86-64 hashes | `PARTIAL` (absorbed by L18 §6.2/§6.4 & §S3) | §2 (`assump:s1`) | Merged benchmark (#2097 `08cc2f5e`) |
| **Literature (15 verified works)** | 15 verified DOIs/arXiv/PMLR, 0 `NOT_VERIFIED` | §1 (`sec:intro`), References (15/15 cited) | Literature |

---

## 5. Open `[HUMAN: ...]` Items

- `[HUMAN: confirm L16 remains consolidated into L07/L18 rather than revived as a standalone GPU systems paper]`
- `[HUMAN: author names, affiliations, date, funding, competing interests]`
- `[HUMAN: confirm AI model versions, human review, editing, and full responsibility in the Generative-AI declaration]`
