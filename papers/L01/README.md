# L01 — Directional Differentiability of D-Optimal Designs

**Working title:** *Support-Certified and One-Sided Directional Differentiability of D-Optimal Designs on Finite Candidate Sets*

**Status:** Current maturity **M0** (reserve evidence exists). **Proposed maturity: M1** (literature reviewed — verified 12 closest prior works with DOIs, claim-by-claim verdicts, and gap statement). The Architect decides M1 at review.

## Candidate claims (hypotheses, not established contributions)

1. **H1 (Computable support certificate & kink examples):** A computable support certificate (§248 (c)) under which the D-optimal design map on finite candidates is differentiable (via the bordered restricted KKT system), plus explicit kink examples (§248 (b)) showing non-differentiability.
2. **H2 (One-sided directional derivatives at degenerate optima):** Existence, QP characterization, and adjoint of one-sided directional derivatives at degenerate optima with linearly independent active matrices (§275, §278), where the two-sided derivative fails.

## Evidence map

| Claim | Gate § | PR | Merge SHA | Report / doc path | Status |
|---|---|---|---|---|---|
| H1 | §248 | #1731 (Issue #1723, [Math] #1708) | `9a33eff` | `docs/P12_GATE.md` §248 | PROVED (exact arithmetic; float64 up to rounding) |
| H2 | §275 | #1928 (Issue #1913, [Math] #1728) | `331b676` | `docs/P12_GATE.md` §275 | PROVED (counterexample + lost-support example) |
| H2 | §278 | #1957 (Issue #1934, [Math] #1922) | `6228eff` | `docs/P12_GATE.md` §278 | PROVED (QP + adjoint + error-propagation bound) |

## What M2–M4 still need

- **M2 (Claims & mathematics locked):** Verify relationship between the (LI) assumption of §278 and classical strong regularity / second-order sufficient conditions (Robinson 1980; Jittorntrum 1984; Bonnans & Shapiro 2000), and determine whether any relaxation beyond (LI) is tractable.
- **M3 (Complete draft):** LaTeX manuscript integrating §248, §275, and §278 (and explicit scope: float64 alone cannot certify $d_i = p$ or $w_i^* = 0$).
- **M4 (Reproducibility & verification):** Independent arbitrary-precision verification scripts and small end-to-end applications demonstrating kink handling in differentiable OED pipelines.
