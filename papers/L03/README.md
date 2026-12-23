# L03 — Certified Mixed-Precision Screening for Optimal Experimental Design

**Working title:** *Certified Mixed-Precision Screening: Low-Precision Scans with Float64 Decisions in Optimal Experimental Design*

**Status:** Current maturity **M0** (evidence exists). **Proposed maturity: M1** (literature reviewed — 14 verified closest works with DOIs/arXiv IDs, claim-by-claim verdicts, and gap statement). The Architect decides M1 at review.

## Candidate claims (hypotheses, not established contributions)

1. **H1 (Decision preservation at stated cost):** A float32 scan paired with a float64 certificate preserves the float64 certificate's decision (no false skip) at a stated computational cost, with certified skip margins replacing ad-hoc tolerances.
2. **H2 (Certified low-precision interval screening):** Interval screening over float32 Gram/sensitivity bounds yields certified candidate elimination for D- and A-optimal designs without per-candidate float64 work.
3. **H3 (Empirical CPU/CUDA trade-off, including negatives):** Measured wall-time and accuracy trade-offs on CPU and CUDA quantify when mixed precision helps and when it does not; negative results (including restricted-scan slowdown and `away` float32 overhead) are retained.

## Evidence map

| Claim | Gate § | PR | Merge SHA | Report / test path | Status |
|---|---|---|---|---|---|
| H1, H2 | P11 §246, §250, §253, §276 | PR #2098 | `c61233ac` | `docs/P11_GATE.md` §246–§276; `tests/test_maximin_float32_scan.py` (`maximin_design(scan="float32")`) | PROVED / OBSERVED |
| H1 | P3 §310, §311 | PR #2187 | `31775e4f` | `docs/P3_GATE.md` §310–§311; `tests/test_maximin_lazy_certified_311.py` | PROVED |
| H1 | P5 §307 | PR #2199 | `5291bf80` | `docs/P5_GATE.md` §307; PR #2199 handoff, `docs/CAPABILITY_MATRIX.md` P3 row (certified §307 margin vs earlier ad-hoc `1e-9` margin, cost of certification: S1-A2 `7.6 s` vs `5.3 s`, S1-A3 `67.6 s` vs `50.3 s` — slowdown, not a float32 effect) | PROVED (conditional) / OBSERVED |
| H3 | — | PR #1942 | `6b068382` | `reports/p11-profile-cuda-2/summary.md` (earlier CUDA float32 profile before cast-once fix) | OBSERVED |
| H3 | — | PR #1993 | `cb1db8f7` | `reports/p11-cuda-float32-cast/summary.md` (`f32/f64` wall ratios: D `mult` 1e6 `0.877×`, D `away` 1e5–1e6 `1.290–1.991×`, A `mult` 1e6 `0.981×`) | OBSERVED |
| H3 | — | PR #2046 | `8e95ca55` | `reports/s1-cpu-baseline/summary.md` (Ryzen 7 4800H: W1 `away` D `0.97×` 8t / `0.99×` 1t; W3 `mult` D `1.12×` 8t) | OBSERVED |
| H3 | P11 §253, §276 | PR #2112 | `e81c523a` | `reports/s1-baseline-cuda/summary.md` (S1-M2 `scan="float32"` vs `"float64"`: CUDA D `1.23×`, CUDA A `1.01×`; CPU D `1.15×`, CPU A `1.01×`) | OBSERVED |
| H3 | P3 | PR #2139 | `e6eecdce` | `reports/s1-maximin-restricted/summary.md` (negative: P1 MISS, `1.150×` restricted intermediate scan) | OBSERVED (negative) |
| H3 | P3 §311 | PR #2204 | `477172fa` | `reports/s1-certified-lazy-gpu/summary.md` (T4 same-host D `screen=True/False` `0.669×`, CPU `0.754×`) | OBSERVED |

## What M2–M4 still need

- **M2 (Claims & mathematics locked):** Wait on `[Math]` #2212 (tighter certified `‖X‖₂` to remove the #2199 §307 slowdown on lazy A) and `[Math]` #2195 (certified `ρ̄_I` for §314 lazy I). Clarify hardware rounding assumptions (`cholesky_inverse` residual envelope vs vendor BLAS/CUDA kernels).
- **M3 (Complete draft):** LaTeX manuscript covering §246/§250/§253/§276/§307/§310/§311, exact per-method CPU/CUDA tables, and explicit negative results (no `1.5×` speedup for `away` D or `maximin` A).
- **M4 (Reproducibility & verification):** Frozen benchmark script for S1-M2 and P11 cast-once workloads with Linux x86-64 frozen hashes (`benchmarks/s1/cases.py --check`) and SHA-256 artifact manifests.
