# L02 — Certified Implicit Differentiation for OED Layers

**Working title:** *Certified Implicit Differentiation and Matrix-Free Adjoints for Optimal Experimental Design Layers*

**Status:** Current maturity **M0** (reserve evidence exists). **Proposed maturity: M1** (literature reviewed — verified 14 closest prior works with DOIs/arXiv IDs, claim-by-claim verdicts, and gap statement). The Architect decides M1 at review.

## Candidate claims (hypotheses, not established contributions)

1. **H1 (Certified implicit derivatives for D/A/I design layers):** Exact KKT/restricted-system implicit derivatives, entropy-regularized D layer with the $\tau \log m$ gap bound (§249), and A/I linear-criterion layers (§252, §255) with computable support/gradient-error guarantees.
2. **H2 (Matrix-free CG adjoint with spectral iteration bound):** Matrix-free $D$-preconditioned CG adjoint for the entropic D layer with spectrum bound $K = 1 + \min(\sum_i w_i d_i^2, \max_i d_i)/\tau$, at most $\min(m, q+1)$ distinct eigenvalues, and a-posteriori gradient-error stopping rule (§251).

## Evidence map

| Claim | Gate § | PR | Merge SHA | Report / doc path | Status |
|---|---|---|---|---|---|
| H1 | §248 | #1731 (Issue #1723, [Math] #1708) | `9a33eff` | `docs/P12_GATE.md` §248 | PROVED (exact arithmetic) |
| H1 | §249 | #1741 (Issue #1735, [Math] #1707) | `6fe695e` | `docs/P12_GATE.md` §249 | PROVED / OBSERVED |
| H2 | §251 | #1798 (Issue #1749, [Math] #1739) | `5f5a543` | `docs/P12_GATE.md` §251 | PROVED (exact-arithmetic bound; residual recomputed) |
| H1 | §252 | #1776 (Issue #1757, [Math] #1729) | `e1a2517` | `docs/P12_GATE.md` §252 | PROVED / OBSERVED (float64 flooring required) |
| H1 | §255 | #1827 (Issue #1770, [Math] #1768) | `bbcd6d4` | `docs/P12_GATE.md` §255 | PROVED / OBSERVED |

## What M2–M4 still need

- **M2 (Claims & mathematics locked):** Compare wall-time and backward-pass error of the §251 matrix-free CG adjoint against generic implicit-differentiation frameworks (e.g., JAXopt/Blondel et al. 2022, cvxpylayers/Agrawal et al. 2019) on matched OED problems.
- **M3 (Complete draft):** LaTeX manuscript integrating §248, §249, §251, §252, and §255, with clear statements of exact-arithmetic vs float64 rounding assumptions.
- **M4 (Reproducibility & verification):** Frozen benchmark scripts covering forward/backward speed and certified gradient-error stopping across $(m, p, \tau)$, including small-$\tau$ underflow behavior (§249 (e), §255 (e)).
