# L07 — Optimality Certificates and Safe Screening for Standardized Maximin Experimental Design

**Title (M6 revision #2392):** *Optimality Certificates and Safe Screening for Standardized Maximin Experimental Design*

**Status:** M6 final restricted technical revision + *Journal of Statistical Planning and Inference* package (`submission/`, Issue #2402, preserved as full reference) + concise *Operations Research Letters* package (`submission-orl/`, Issue #2448, FIT, 5 pp `[final,5p]`, Scientist decision #2399; maturity stays M6; M7 is a human decision). Evidence cutoff: `main` at `f50c806d` plus bounded full-set CPU audit `reports/l07-fullset-audit/` (M6 revision `f8d60159`) and W26 held-out H72 limitation (`reports/w26-heldout/summary.md`, `ecb8040a`).

## Core claims (M6 scope, B1–B10)

1. **C1 (Enclosed-normalizer certificates):** Finite-scenario standardized maximin D/A/I optimality certificates (§161/§162) are computable directly from qualified local solves without exact local optima, using only the current scenario matrices, sensitivities, and any simplex multiplier $\lambda$.
2. **C2 (All-optima safe screening & $\kappa_k$-free leverage rule):** Permanent safe screening rules for finite-scenario standardized maximin D (§299, piecewise for $\lambda_k > 0$ vs $\lambda_k = 0$), A (§302), I (§323 via congruence), and the $\kappa_k$-free A/I leverage rule (§332) eliminate provably suboptimal candidates at any positive duality gap without uniqueness assumptions (distinguished from temporary lazy skips in `interior_point.py`). Section `sec:screen-lit` gives the $K=1$ comparison to Harman & Pronzato (2007), Pronzato (2013), Pronzato & Sagnol (2021), and Sagnol & Pronzato (2023) without claiming single-scenario domination. Joint deletion-loss certification (§303/§308) is infeasible on S1-M1/M2.
3. **C3 (A-posteriori binary64 envelopes & full-set coverage):** Temporary lazy full-set certificate scans (§306/§310/§311/§324) and balanced-tree assembly-error-aware certified ratios (§315/§317/§322) certify the returned design over the original full $m$-candidate set (`interior_point.py` L217–L222, L260–L265; verified by `reports/l07-fullset-audit/`). Every binary64 assumption is audited in Appendix Table `tab:fp-assumptions`.
4. **C4 (Supporting empirical evaluation on structured $p=2$ S1):** Full-set certified ratios above $1 - 10^{-6}$ on frozen S1-M1/M2 (structured $p=2$ exponential-decay model, not general high-dimensional OED), separated same-host effects of temporary lazy skips vs permanent safe screening, and seven negative results; supporting L16/L03 engineering tables are in Appendix `app:eng`.

## Evidence map

| Claim | Gate § | PR | Merge SHA | Report / test path | Status |
|---|---|---|---|---|---|
| H1 | §161, §162 | PR #853 (evaluator PR #882) | `428881e6` (`980ae43e`) | `docs/P3_GATE.md` §161–§162 (exact rational oracles) | PROVED |
| H1 | §163 | PR #895, PR #925 | `e4e814a7`, `f2806169` | `docs/P3_GATE.md` §163 (smoothed FW) | PROVED |
| H1 | §164 | PR #967 | `1df6a984` | `docs/P3_GATE.md` §164 (away-step FW) | PROVED |
| H1 | §165 | PR #972 | `28500d14` | `docs/P3_GATE.md` §165 (rounding) | PROVED |
| H2 | §299 | #2111 | `aa9c7aa` | `docs/P3_GATE.md` §299 (`maximin_design(screen=True)`) | PROVED |
| H2 | §302 | #2138 | `fd5d5d2` | `docs/P3_GATE.md` §302 (`maximin_design(A, screen=True)`) | PROVED |
| H2 | §303, §308 | #2141, #2161 | `08bb149`, `384feef` | `reports/s1-deletion-308/summary.md` (NO on S1-M1/M2 at $\delta' \le 10^{-7}$) | PROVED (bound); OBSERVED (negative feasibility) |
| H3 | §306 | #2152, #2153 | `291f463`, `c6e5d53` | `docs/P3_GATE.md` §306; `reports/s1-lazy-cuda/` | PROVED |
| H3 | §310, §311 | #2187 | `31775e4` | `docs/P3_GATE.md` §310–§311; `tests/test_maximin_lazy_certified_311.py` | PROVED |
| H3 | §315 | #2200 | `58008a8` | `docs/P3_GATE.md` §315 (`ratio_bound_certified` = `0.999999167496` on S1-M2) | PROVED (conditional on arithmetic); OBSERVED |
| H4 | — | #1978, #2007 | `1079256`, `4c9fb31` | `reports/p3-maximin-active-set-stalls/summary.md` (1/7 vs 1/7 certified on stalled logistic) | OBSERVED |
| H4 | §311 | #2204 | `477172f` | `reports/s1-certified-lazy-gpu/summary.md` (`screen=True` vs `screen=False` with lazy scan on in both runs — T4 D: `0.669×`, CPU D: `0.754×`; A: `0.927×`/`0.834×`) | OBSERVED |
| H4 | §311 | #2187 | `31775e4` | CPU S1-M2 D `screen=True/False` `0.719×` (cited in #2207) | OBSERVED |

## What M2–M4 still need

- **M2 (Claims & mathematics locked):** `[Math]` follow-up on certified A-criterion assembly-aware ratio (§315 notes the A interval route is proved but not yet wired in code); clarify how `cholesky_inverse` vs triangular-solve bounds interact with vendor BLAS/CUDA kernels when claiming hardware-independent outward certification.
- **M3 (Complete draft):** LaTeX manuscript integrating H1–H4, proofs of §161/§162/§299/§302/§311/§315, and honest scope (finite scenarios, not continuum parameter sets; negative §308 deletion feasibility on S1-M1/M2; CUDA A currently slower than 1-thread CPU A at `82.685 s` vs `55.072 s`).
- **M4 (Reproducibility & verification):** Frozen benchmark script reproducing S1-M1/M2 tables (CPU and T4 GPU), including `benchmarks/s1/cases.py --check` Linux x86-64 frozen hashes; optional comparison against an SDP baseline (e.g., Duarte–Sagnol–Wong formulation) on small/medium $m$ to quantify exact scalability crossover.

## M2 case — plausible distinct contribution

**Claim:** Combining enclosed-normalizer finite-scenario standardized maximin certificates, safe multi-scenario D/A/I screening at positive gap, and outward float64 lazy scans certifies $10^{-6}$ maximin D designs at $m = 10^6$ on CPU and GPU and certified A and I ratios at $m = 10^6$ on 1 CPU thread, without exact local optima or exact arithmetic.

**Closest prior work (from `AUDIT.md`):**
- **Item 3 — Harman & Pronzato (2007):** tightens single-scenario D-optimal point elimination in exact arithmetic; no multi-scenario maximin, enclosed local normalizers, or A/I screening.
- **Item 6 — Sagnol & Pronzato (2023):** fast safe screening for single-criterion Bayesian c/L (incl. A) design via quadratic Lasso; no D-optimality, no maximin, and no outward floating-point lazy scan.
- **Item 16 — Rump (2010):** rigorous verified linear algebra and SPD tests; does not compose a posteriori `cholesky_inverse` score envelopes, step factors, and assembly bounds into a maximin lazy-scan certificate.

**Evidence:**
- §317 certified A ratio ([`docs/P3_GATE.md`](../../docs/P3_GATE.md), PR #2231, `356141db`).
- §322 certified I ratio ([`docs/P3_GATE.md`](../../docs/P3_GATE.md), PR #2264, `a0bdd294`; S1-M1 I certified `0.999999783696`).
- §323 I safe screening ([`docs/P3_GATE.md`](../../docs/P3_GATE.md), PR #2272, `19f7f867`).
- Existing §311/#2187, §315/#2200, and #2204 rows in the evidence map above.
- §324 certified lazy maximin I scan ([`docs/P3_GATE.md`](../../docs/P3_GATE.md), PR #2280, `c87fa544`) and S1 I screening report ([`reports/s1-maximin-i/summary.md`](../../reports/s1-maximin-i/summary.md), PR #2281, `c79ad155`; S1-M2 I certified `0.9999998068743485`).

**What is NOT yet shown:**
- §323 I safe screening removed `0` candidates on S1-M1 and S1-M2 (#2281); `screen=True` did not change the solve.
- §332 κ-free leverage screening (PR #2344, `e1ffbe1e`) screens 6 711 of 100 001 candidates on S1-M1 I and 70 372 of 1 000 001 (7.04 %) on S1-M2 A with certificates unchanged, but S1-M2 A wall rises 1.070× (AMD host); a screening speed-up is not yet shown.
- Lazy §332 leverages (PR #2351, `3f998327`): same mask, ℓ computed for 6.80 % of S1-M2 A candidates, wall 1.082× → 1.021× of the pre-§332 run (AMD host); on a T4, §332 changes S1-M2 I wall by 0.958× with 67 113 screened (PR #2352, `8d6218b0`).
- §308 deletion feasibility is negative on S1-M1/M2 (NO at $\delta' \le 10^{-7}$).
- CUDA A is slower than 1-thread CPU A (#2204: `82.685 s` vs `55.072 s`; #2274 outer-loop profile).
- No SDP baseline comparison is included yet.

## Manuscript map

| Item in `main.tex` | Gate § / Report source | Math Issue | Status |
|---|---|---|---|
| Theorem 1 (D certificate) | `docs/P3_GATE.md` §161 | — | PASS (2026-12-25, #2366/#2371) |
| Theorem 2 (A/I certificate) | `docs/P3_GATE.md` §162 | — | PASS (2026-12-25, #2366/#2371) |
| Remark 1 (FW, away, rounding) | `docs/P3_GATE.md` §163–§165 | #856, #893, #894 | PASS |
| Theorem 3, Corollary 1 (D screen) | `docs/P3_GATE.md` §299 | #2093 | PASS |
| Theorem 4 (A screen) | `docs/P3_GATE.md` §302 | #2108 | PASS |
| Theorem 5 (I screen via congruence) | `docs/P3_GATE.md` §323 | #2261 | PASS |
| Proposition 1 (κ-free leverage screen) | `docs/P3_GATE.md` §332 | #2332 | PASS |
| Remark 2 (deletion loss & neg. feasibility) | `docs/P3_GATE.md` §303, §308; `reports/s1-deletion-308/summary.md` | #2106, #2124, #2136, #2143 | PASS / NO |
| Proposition 2 (certified lazy scan) | `docs/P3_GATE.md` §306, §310, §311, §324 | #2123, #2157, #2163, #2267 | PASS |
| Theorem 6 (certified D/A/I ratios) | `docs/P3_GATE.md` §315, §317, §322 | #2184, #2213, #2244 | PASS (cond.) |
| Proposition 3 (L03 float32 scan) | `docs/P11_GATE.md` §246, §250, §253, §276 | #1709, #1730, #1750, #1786 | PASS |
| Table 1 (certified ratios at m = 10⁶) | `reports/l07-fullset-audit/summary.md` (#2392, B8); `reports/s1-maximin-i/summary.md` (#2281); prior `CHANGELOG.md` (#2200, #2231, #2264) | — | OBSERVED |
| Table 2 (screening vs lazy effect) | `reports/s1-certified-lazy-gpu/summary.md` (#2204); `CHANGELOG.md` (#2187); `reports/s1-maximin-i/summary.md`; `reports/s1-maximin-lev-screen/summary.md`; `reports/s1-maximin-lev-screen2/summary.md` | — | OBSERVED |
| Section `sec:neg` (negative results) | `reports/s1-maximin-i/summary.md`, `s1-maximin-lev-screen/`, `s1-maximin-lev-screen2/`, `s1-maximin-inactive-cert/` (#2360), `s1-deletion-308/`, `s1-certified-lazy-gpu/`, `p3-maximin-active-set-stalls/` | #2342 | OBSERVED / NO |
| Appendix Table `tab:fp-assumptions` | `src/torchoed/solvers/maximin.py`, `interior_point.py`, `certificates/robust.py`; `docs/P3_GATE.md` §310–§322 | — | AUDITED (B6) |
| Appendix `app:eng` (L16 & L03 tables) | `reports/s1-maximin-i-seeded-locals/`, `s1-cuda-i-active-locals/`, `s1-cuda-i-seeded-profile/`, `p11-cuda-float32-cast/`, `s1-baseline-cuda/`, `s1-maximin-restricted/` | — | OBSERVED |
| Appendix Table `tab:prov` | `docs/P3_GATE.md`, `docs/P11_GATE.md`, Issue #83 | #856–#2342 | PASS |
