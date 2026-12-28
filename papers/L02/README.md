# L02 — Certified Implicit Differentiation for OED Layers

**Working title:** *Certified Implicit Differentiation and Matrix-Free Adjoints for Optimal Experimental Design Layers*

**Status:** Current maturity **M1** · **Proposed maturity: M2** (overlap audit against L01 and `NARROW` distinctness decision complete in `AUDIT.md`; Architect decides at review). Evidence cutoff: `main` at `1665085a`.

## Candidate claims (narrowed after L01 overlap audit; §248 removed and cited as L01 prerequisite)

1. **H1 (Entropic D/A/I and linear-criterion A/I design layers; §249, §252, §255):** Entropy-regularized D-optimal (§249) and A/I-optimal (§255) design layers exploiting rank-$q$ ($q = p(p+1)/2$) Woodbury adjoints and $\tau \log m$ gap bounds (citing Nesterov 2005 for generic smoothing), together with A/I linear-criterion layers (§252). Unregularized D-optimal differentiation and its finite-gap support certificate (§248) belong to **L01** and are cited as a prerequisite only, never claimed by L02.
2. **H2 (Matrix-free CG adjoint with spectral iteration bound; §251):** Matrix-free $D$-preconditioned CG adjoint for the entropic D layer with spectrum bound $K = 1 + \min(\sum_i w_i d_i^2, \max_i d_i)/\tau$, at most $\min(m, q+1)$ distinct eigenvalues, and a-posteriori gradient-error stopping rule $E_{\text{grad}}$ (§251).

## Evidence map

| Claim | Gate § | PR | Merge SHA | Report / doc path | Status |
|---|---|---|---|---|---|
| Prerequisite (L01) | §248 | #1731 (Issue #1723, [Math] #1708) | `9a33eff` | `docs/P12_GATE.md` §248 | Cited from **L01** (not claimed by L02) |
| H1 | §249 | #1741 (Issue #1735, [Math] #1707) | `6fe695e` | `docs/P12_GATE.md` §249 | PROVED / OBSERVED |
| H2 | §251 | #1798 (Issue #1749, [Math] #1739) | `5f5a543` | `docs/P12_GATE.md` §251 | PROVED (exact-arithmetic bound; residual recomputed) |
| H1 | §252 | #1776 (Issue #1757, [Math] #1729) | `e1a2517` | `docs/P12_GATE.md` §252 | PROVED / OBSERVED (float64 flooring required) |
| H1 | §255 | #1827 (Issue #1770, [Math] #1768) | `bbcd6d4` | `docs/P12_GATE.md` §255 | PROVED / OBSERVED |

## Distinctness Decision Summary (see `AUDIT.md`)

- **Decision: `NARROW`** — §248 is assigned to L01 and removed from L02's claimed contributions (kept only as a cited prerequisite), and generic implicit-function-theorem differentiation / Nesterov's $\tau \log m$ smoothing bound are not claimed as new; L02's distinct central claim is the §251 matrix-free $D$-preconditioned CG adjoint (exact spectral bound $K$, $\le \min(m, q+1)$ distinct-eigenvalue count, and computable a-posteriori gradient-error stopping rule $E_{\text{grad}}$) together with the §249/§255 entropic D/A/I and §252 A/I layer formulations.
