# L15 — Task-Aware Information-Optimal Data Selection

**Working title:** *Task-Aware Information-Optimal Data Selection: Prediction-Oriented Criteria, Equivalence Stopping, and Limits Under Frozen-Embedding Probes*

**Status:** Current maturity **M0** (partial evidence exists on `v_opt` for BANKING77 only). **Proposed maturity: M1** (literature reviewed — verified 12 closest prior works with DOIs/arXiv IDs, claim-by-claim verdicts, and gap statement). The Architect decides M1 at review.

*Scope boundary:* Failure-regime literature for parameter-oriented `logdet` / `diversity` selection is already audited in [`papers/L14/AUDIT.md`](../L14/AUDIT.md) and is cited rather than duplicated here.

## Candidate claims (hypotheses, not established contributions)

1. **H1 (Task-targeted criterion reduces the L14 failure gap):** Replacing parameter-oriented D-optimality (`logdet`) with a task-targeted prediction criterion (`v_opt` / I-optimality on probe features with `B = X_pool^T X_pool / m`) reduces the L14 accuracy gap relative to `random` on frozen embedding linear probes.
2. **H2 (Certified equivalence-theorem stopping at scale):** A certified equivalence-theorem stopping rule (dual lower bound / gap from Kiefer–Wolfowitz general equivalence theory) carries over to task-aware V-/I-optimal selection at scale.

## Evidence map

All commits verified with `git log` on `main` (`dfd9cff6`). All P14 benchmark runs below were measured on `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD` / AMD Ryzen 7 4800H (Windows 11, Python `3.14.6`, torch `2.15.0+cpu`, 4 threads).

| Claim | Gate § | PR | Merge SHA | Report / test path | Status |
|---|---|---|---|---|---|
| Context (L14 baseline) | — | #1816 | `9c5e12a` | `reports/p14-w87/` (protocol v2 linear-probe head, BANKING77) | OBSERVED |
| Context (cluster quotas) | `docs/P14_GATE.md` §259 | #1848 | `59cede7` | `reports/p14-w87-groups/summary.md` (held-out accuracy at `k = 500` / `k = 2 000`: `logdet_groups` 0.3831 / 0.6663 vs `random` 0.4985 / 0.7258) | OBSERVED (negative repair) |
| H1 (`v_opt` vs `logdet`) | `docs/P10_GATE.md` §219 | #1865 | `31a6063` | `reports/p14-w87-v/summary.md` (BANKING77 only; held-out accuracy at `k = 500` / `k = 2 000`: `v_opt` 0.2802 / 0.6036 vs `logdet` 0.1679 / 0.5240 vs `random` 0.4985 / 0.7258; `rel ‖x‖²` [mean `‖x‖²` of selected rows / pool mean] 2.968× / 2.309×; `Φ_V` lower-bound gap 0.000023 / 0.000001) | OBSERVED (partial: closes part of gap, still below `random`) |
| Context (RQ1 diagnostics) | — | #2024 | `a616958` | `reports/s-rq1-diagnostics/summary.md` (BANKING77 & CLINC150; `logdet` & `diversity` only, no `v_opt`) | OBSERVED |
| Context (RQ1 class quotas) | `docs/P14_GATE.md` §287 | #2033 | `b37ba0a` | `reports/s-rq1-stratified/summary.md` (`logdet_prop` trails `strat_random` by 11.5–28.6 pp; no `v_opt`) | OBSERVED (negative repair) |
| H1 (CLINC150 / other backbones) | — | — | — | `v_opt` or c-optimal selection on CLINC150, other datasets, or other backbones | NOT_RUN |
| H1 (task-aware baselines) | — | — | — | Direct comparisons against BAIT, CRAIG, GRAD-MATCH, GLISTER, influence/LESS | NOT_RUN |
| H2 (certified stopping at scale) | `docs/P10_GATE.md` §219 (a) | #1865 | `31a6063` | Small-scale PROVED convexity / Frank–Wolfe certificate for `Φ_V` (PR #1865, `31a6063d`); certified equivalence-theorem stopping for V-/I-optimal selection at `m = 10^5–10^6` | PROVED (small-scale) / NOT_RUN (at `m = 10^5–10^6`) |

*Note:* §259 and §287 are in `docs/P14_GATE.md`, and §219 is in `docs/P10_GATE.md`.

## What M2–M4 still need

- **M2 (Claims & mathematics locked):** Prove or tighten the certified equivalence-theorem stopping bound for large-scale discrete/continuous task-aware V-/I-optimal selection (**H2**), and run `v_opt` on CLINC150 plus at least one second backbone or downstream target matrix `B` (distinct from the pool covariance).
- **M3 (Complete draft):** Draft comparing prediction-oriented optimal design (`v_opt`, c-opt) against modern task-aware data-selection baselines (BAIT, CRAIG, GRAD-MATCH, GLISTER, LESS/influence) under a unified protocol.
- **M4 (Reproducibility & verification):** Frozen benchmark comparing `v_opt` (and any regularized/clipped task-aware variant) against `random`, `logdet`, and at least one gradient-matching or influence baseline on multiple datasets, with wall-time and certificate-gap tables.
