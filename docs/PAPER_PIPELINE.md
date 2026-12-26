# Scientific publication pipeline (public status)

Status of the S5 candidate manuscripts (Scientist decision 2026-12-16, Issue #1958). Manuscripts are developed in `papers/<ID>/` of this public repository (Scientist decision 2026-12-23, Issue #2198, superseding the 2026-12-16 private-workspace rule); formal submission, arXiv posting, venue, authorship and fees stay Scientist decisions. This page is the registry: candidate IDs, maturity, evidence, blockers and next milestones. Working titles are seeds, not established contributions; novelty is not established for any candidate.

Maturity: M0 idea · M1 literature reviewed · M2 plausible distinct contribution · M3 core claims independently verified · M4 evidence complete · M5 full draft · M6 internal and Scientist review · M7 submission-ready.

| ID | Working focus | Discipline | Public evidence | Maturity | Next milestone | Blocker |
|---|---|---|---|---|---|---|
| L01 | Directional differentiability of D-optimal designs | Applied mathematics | P12 §275 (#1928), §278 (#1957); `papers/L01/` (PR #2250) | M1 | M2: verify (LI) vs strong regularity / second-order sufficient conditions (§278) | — |
| L02 | Certified implicit differentiation for OED | Optimization | P12 §248–§252; `papers/L02/` (PR #2250) | M1 | M2: compare §251 CG adjoint vs generic implicit-differentiation frameworks | — |
| L03 | Certified mixed-precision screening | Numerical analysis | P11 float32 reports (#1942, #1993); `papers/L03/` (PR #2234) | M2 (proposed in #2289) | M3: independent verification of the core claims | — |
| L04 | Matrix-free optimality certificates for sensor placement | Applied mathematics | P8 §244, §245, §247 | M0 | evidence mapping | not prioritised |
| L05 | Probabilistic efficiency bounds for Bayesian inverse problems | Probability/statistics | to be mapped | M0 | evidence mapping | not prioritised |
| L06 | Certified continuous-domain robust design | Operations research | P9 §202, §204, §281, §285; catalogue #1918 | M0 | evidence mapping | not prioritised |
| L07 | Certified active-set maximin design | Optimization | #1924 (PR #1978), #1992 (PR #2007); `papers/L07/` (PR #2218); evidence cutoff `f50c806d` (#2363) | M6 | M7: Scientist publication decision on the revised PDF (#2363) | — |
| L08 | Distributionally robust value of sample information | Operations research | P13 §261 | M0 | evidence mapping | not prioritised |
| L09 | Optimal input design over continuous frequency domains | Control | to be mapped | M0 | evidence mapping | not prioritised |
| L10 | Certified approximation of multi-objective frontiers | Optimization | P15 §257–§266, §271 | M0 | evidence mapping | not prioritised |
| L11 | Loose information bounds and near-optimal decisions | Information theory/statistics | #1956, [Math] #1964; `papers/L11/` (PR #2219); certified 600-cell table (PR #2362); evidence cutoff `f50c806d` (#2363) | M6 | M7: Scientist publication decision on the revised PDF (#2363) | — |
| L12 | Certified finite-shot Bayesian quantum design | Applied mathematics | P17 exit (#1949, #1951) | M0 | evidence mapping | not prioritised |
| L13 | Bayesian causal effect estimation under unknown noise | Probability/statistics | P16 §279 (#1966), #1967 | M0 | evidence mapping | not prioritised |
| L14 | When information-optimal data selection fails | AI | P14 #1816, #1848, #1865; RQ1 #2273, #2292, #2294, #2301, #2313; `papers/L14/` (PR #2220); evidence cutoff `f50c806d` (#2363) | M6 | M7: Scientist publication decision on the revised PDF (#2363) | — |
| L15 | Task-aware information-optimal data selection | AI | P14 (with L14); `papers/L15/` (PR #2252) | M1 | M2: tighten certified stopping bound for V-/I-opt (H2); run `v_opt` on CLINC150 + second backbone/target `B` | — |
| L16 | Scalable information optimization on GPUs | Scientific computing | P5 and P11 GPU reports; `papers/L16/` (PR #2235); `reports/s1-warm-lazy-i/summary.md` (#2287, stacked PR #2314) | M2 (proposed in #2315) | M3: independent verification of the core claims | — |
| L17 | Scientist-agent engineering for scientific software | AI for Science | repository history | M0 | deferred to W30 | not prioritised |
| L18 | TorchOED: a PyTorch-native OED framework | Scientific software | `docs/TECH_REPORT.md` | M0 | consolidated technical report | release (Scientist) |

**First batch (Scientist decision 2026-12-25, #2363).** L11, L07 and L14 are frozen at the evidence cutoff `main` = `f50c806d` (2026-12-25). L11 covers surrogate failure under skewed priors and certified regret ratios; the two-stage causal results are a companion direction. L07 covers certified standardized maximin D/A/I with safe screening and floating-point envelopes, and absorbs the L16 GPU evidence as one subsection. L14 covers failure regimes, failed repairs and prospective diagnostics on frozen embeddings. Owner of record: the Claude Architect (specification, verification, review); drafting by the Engineer relay. Targets: one full draft by 2026-12-27 (L11 first) and all three by 2026-12-30. M3 and M4 are recorded only after independent verification of the frozen scope; M5 only for a complete draft. L03 and L16 are M2 reserves. Status 2026-12-26: all three full drafts with figures are merged (L11 #2373/#2377; L07 #2375/#2378/#2387; L14 #2376/#2379/#2388); core claims rest on ARCHITECT VERIFICATION: PASS gates; maturity M5, awaiting Scientist review (M6). Status 2026-12-27: the M6 revisions per the Scientist review are merged (L14 #2395, L07 #2396 with the full-set CPU audit `reports/l07-fullset-audit/`, L11 #2394), each with `papers/<ID>/REVIEW_RESPONSE.md`; maturity M6, and the revised PDFs return to the Scientist for the publication decision (M7 is not automatic).

Changes to this table are made only from verified evidence; no counts are inflated.
