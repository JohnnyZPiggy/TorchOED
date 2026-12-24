# L16 — Scalable Certified Optimal Experimental Design on GPUs

**Working title:** *Certified Information Optimization at Million-Candidate Scale: Where GPUs Help and Where They Lose*

**Status:** Current maturity **M0** (evidence exists). **Proposed maturity: M1** (literature reviewed — 15 verified closest works with DOIs/arXiv IDs/PMLR venues, claim-by-claim verdicts, and gap statement). The Architect decides M1 at review.

## Candidate claims (hypotheses, not established contributions)

1. **H1 (Million-candidate certified solves):** Approximate and finite-scenario standardized maximin D/A designs at `m = 10^6` candidates are solved with float64 certificates on commodity GPUs (Tesla T4) and CPU using PyTorch-only kernels.
2. **H2 (Honest GPU vs CPU characterization, including negatives):** Phase-split profiling identifies where CUDA accelerates (large scans, multiplicative D/A (T4, m = 10⁶: #1468, #1119), maximin D) and where CUDA loses (e.g., maximin A dominated by small per-scenario local solves, `82.7 s` CUDA vs `55.1 s` 1-thread CPU in #2204).
3. **H3 (Reproducible frozen benchmark S1):** Frozen solver-level benchmark cases (`benchmarks/s1/`) with Linux x86-64 input hashes and same-host CPU/GPU baselines enable repeatable scaling and ablation studies.

## Evidence map

| Claim | Gate § | PR | Merge SHA | Report / test path | Status |
|---|---|---|---|---|---|
| H1 | P5 §172, §174 | PR #774, PR #779 | `d945861e`, `8f0ab5a0` | `reports/w21-approx-rank-gpu/summary.md`, `reports/w21-rank-scale-gpu/summary.md` (rank-two scaling curve through `10^7`) | OBSERVED |
| H1 | P5 §172, §174 | PR #1965 | `bdde8171` | `reports/p5-cuda-a-1e6/summary.md` (CUDA T4 A-optimal `10^6`) | OBSERVED |
| H1, H2 | P11 §246–§253 | PR #1993 | `cb1db8f7` | `reports/p11-cuda-float32-cast/summary.md` (T4 cast-once D/A at `10^5`/`10^6`, `tol=1e-6`: `away` f64 `11.23 s` D, `51.53 s` A at `10^6`) | OBSERVED |
| H1 | P3 §161–§162 | PR #2072 | `8b829a54` | `reports/p3-maximin-million-cuda/summary.md` (active-set maximin at `m = 10^6`: T4 `34.64 s` D / `109.06 s` A; same-host CPU `47.76 s` D / `136.54 s` A) | OBSERVED |
| H2 | P3 §161–§162 | PR #2081 | `b9dceafc` | `reports/p3-maximin-million-profile/summary.md` (CUDA vs CPU phase split at `m = 10^6`) | OBSERVED |
| H1 | P5 §304 | PR #2168 | `54269a54` | `docs/CAPABILITY_MATRIX.md` (PR #2168 entry; CPU S1-A3 `m = 10^6` certified in `49.1 s` vs `300 s` cap) | PROVED / OBSERVED |
| H1 | P3 §315 | PR #2200 | `58008a85` | `docs/P3_GATE.md` §315 (rounding-certified maximin D ratio) | PROVED |
| H1 | P3 §317 | PR #2231 | `356141db` | `docs/P3_GATE.md` §317 (rounding-certified maximin A ratio) | PROVED |
| H1, H2 | P3 §310, §311 | PR #2187, PR #2204 | `31775e4f`, `477172fa` | `reports/s1-certified-lazy-gpu/summary.md` (lazy skip test; same-host T4 S1-M2 D `screen=True` `12.781 s` CUDA vs `28.870 s` 1-thread CPU, `screen=True/False` `0.669×` CUDA / `0.754×` CPU; S1-M2 A `82.685 s` CUDA vs `55.072 s` 1-thread CPU) | PROVED / OBSERVED |
| H2 | P5 / S RQ3 | PR #2229 | `0611b51a` | `reports/s1-cuda-a-profile/summary.md` (same-host T4 phase split: A locals `59.428 s` CUDA [71.6% of `83.026 s` wall] vs `44.408 s` 1-thread CPU) | OBSERVED |
| H3 | S1 | PR #2097 | `08cc2f5e` | `benchmarks/s1/cases.py`, `reports/s1-baseline-cpu/summary.md` (frozen Linux x86-64 hashes and CPU baseline) | OBSERVED |

## What M2–M4 still need

- **M2 (Claims & mathematics locked):** Track `[Math]` #2212 (certified `‖X‖₂` for lazy A) and #2195 (certified `ρ̄_I` for §314 lazy I).
- **M3 (Complete draft):** LaTeX manuscript detailing batched GPU kernels, rank-two updates, lazy sensitivity scans, phase-split timings, and negative results (CUDA A slowdown, `away` float32 overhead).
- **M4 (Reproducibility & verification):** Single-command reproduction of S1-A1..A3 and S1-M1..M2 tables with `benchmarks/s1/cases.py --check`, hardware specs, and SHA-256 artifact manifests; optional comparison against an external solver (e.g., `OptimalDesign` `od_REX` / SOCP) on smaller `m` to anchor crossover.
