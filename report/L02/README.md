# L02 — Certified Implicit Differentiation for OED Layers

**Working title:** *Certified Implicit Differentiation and Matrix-Free Adjoints for Optimal Experimental Design Layers*

**Status:** Current maturity **M6** (complete short draft #2425 / PR #2427 `ee465259`) · **M6 technical revision** merged (#2436 / PR #2437 `59a7fccf`) · **AML Letter fit assessment (#2444, G0′): `NEEDS_SCIENTIST`** (no `submission/` package created; see `papers/L02/REVIEW_RESPONSE.md`). Evidence cutoff: `main` at `7bb69db2` (after #2421 `5c6b5d84`).

## Manuscript map (`main.tex` / `main.pdf`)

- **Section 1 (Introduction):** design layers, narrowed contribution (§251 spectrum bound $K$ and $E_{\text{grad}}$ stopping rule), classical baselines, and relation to L01 (§248 cited as prerequisite only).
- **Section 2 (Setting and Notation):** finite-candidate entropic D-optimal problem, $D + UU^\top$ bordered adjoint, and supporting entropic D layer proposition (§249).
- **Section 3 (Main Results, §251):** Theorem 1 (spectrum bound $K$, false-bound counterexample, classical CG termination/rate consequences), Theorem 2 (tangent coercivity $\mu$ and recomputed-residual $E_{\text{grad}}$ stopping rule), and Proposition 2 (low-rank preconditioner condition number $1 + \sigma_{k+1}(C)$).
- **Section 4 (Supporting Layers, §252 and §255):** Proposition 3 (linear-criterion A/I layer, uniqueness, support certificate, float64 flooring) and Proposition 4 (entropic A/I layer, exact low-rank Hessian factor, Woodbury adjoint, $\tau \log m$ gap).
- **Section 5 (Numerical Evidence):** `reports/p12-cg-adjoint/summary.md` six-row table and negative timing/RSS result, plus exact gate oracles (§249(f), §252(d), §255(f)) and unit-test map.
- **Section 6 (Limitations and Negative Results)** and **Section 7 (Related Work)** from `AUDIT.md`.

## Candidate claims (narrowed after L01 overlap audit; §248 removed and cited as L01 prerequisite)

1. **H1 (Entropic D/A/I and linear-criterion A/I design layers; §249, §252, §255):** Entropy-regularized D-optimal (§249) and A/I-optimal (§255) design layers exploiting rank-$q$ ($q = p(p+1)/2$) Woodbury adjoints and $\tau \log m$ gap bounds (citing Nesterov 2005 for generic smoothing), together with A/I linear-criterion layers (§252). Unregularized D-optimal differentiation and its finite-gap support certificate (§248) belong to **L01** and are cited as a prerequisite only, never claimed by L02.
2. **H2 (Matrix-free CG adjoint with spectral bound $K$ and $E_{\text{grad}}$ stopping rule; §251):** Matrix-free $D$-preconditioned CG adjoint for the entropic D layer with explicit OED spectrum bound $K = 1 + \min(\sum_i w_i d_i^2, \max_i d_i)/\tau$ and computable a-posteriori feature-gradient stopping rule $E_{\text{grad}}$ (§251). The exact-arithmetic CG finite-termination count ($\le \min(m, q+1)$ iterations) is classified as `classical up to specialisation` (Hestenes & Stiefel 1952; Saad 2003) and is stated, not claimed.

## Evidence map

| Claim | Gate § | PR | Merge SHA | Report / doc path | Status |
|---|---|---|---|---|---|
| Prerequisite (L01) | §248 | #1731 (Issue #1723, [Math] #1708) | `9a33eff` | `docs/P12_GATE.md` §248 | Cited from **L01** (not claimed by L02) |
| H1 | §249 | #1741 (Issue #1735, [Math] #1707) | `6fe695e` | `docs/P12_GATE.md` §249 | PROVED / OBSERVED |
| H2 | §251 | #1798 (Issue #1749, [Math] #1739) | `5f5a543` | `docs/P12_GATE.md` §251 | PROVED (exact-arithmetic bound; residual recomputed) |
| H1 | §252 | #1776 (Issue #1757, [Math] #1729) | `e1a2517` | `docs/P12_GATE.md` §252 | PROVED / OBSERVED (float64 flooring required) |
| H1 | §255 | #1827 (Issue #1770, [Math] #1768) | `bbcd6d4` | `docs/P12_GATE.md` §255 | PROVED / OBSERVED |

## Distinctness Decision Summary (see `AUDIT.md`)

- **Decision: `NARROW`** — §248 is assigned to L01 and removed from L02's claimed contributions (kept only as a cited prerequisite), generic implicit-function-theorem differentiation, Nesterov's $\tau \log m$ smoothing bound, and residual-based a-posteriori hypergradient stopping (Ehrhardt & Roberts 2024) are not claimed as new, and the CG finite-termination count ($\le \min(m, q+1)$ iterations) is classified as `classical up to specialisation` (Hestenes & Stiefel 1952; Saad 2003; stated, not claimed); L02's plausibly distinct content is the OED-specific spectrum bound $K = 1 + \min(\sum_i w_i d_i^2, \max_i d_i)/\tau$ (§251(a)) and the explicit feature-gradient transfer constant in $E_{\text{grad}}$ (§251(b)) (exact-arithmetic bound; float64 values are numerical stopping indicators, not rigorous enclosures), with the §249/§252/§255 layers as supporting formulations.
