# L11 — Loose Information Bounds and Near-Optimal Decisions

**Title:** *When Loose Information Surrogates Mislead: Certified Achieved Information Ratios for Bayesian Hypothesis-Discrimination Designs under Skewed Priors*

**Status:** M6 final restricted technical revision + *Statistics & Probability Letters* package (`submission/`, Issue #2401, Scientist decision #2399; maturity stays M6; M7 is a human decision). Evidence cutoff: `main` at `f50c806d` (M6 revision `299461cb`).

## Revised Claims (C1–C4)

- **Attributed (not claimed):** $L_\pi(n) \le I(n)$ (pairwise Bhattacharyya / Chernoff $\alpha = 1/2$ lower bound) and $F(n) \ge I(n)$ (pairwise KL upper bound) are due to Kolchinsky and Tracey (2017, DOI `10.3390/e19070361`).
- **C1 (Impossibility, §298):** Along a varying $K=2$ scalar Gaussian sequence $(\lambda_1, \lambda_2) = (1/(2k), k)$ with $p = e^{-k^2}$, the achieved information ratio $r = I(n_L)/I^* \to 0$ (both integer and real Gamma-experiment allocations §295), distinct from the positive fixed-family limit $0.0954427$ in §290(a).
- **C2 (Nonuniform-prior ratio guarantees, §296 & §305):** Complementary upper bound $U_\pi(n)$, allocation ratio guarantee $c(K, \pi_{\min}) \sim 1/(2\log(1/\pi_{\min}))$, and a-posteriori certificates $L_\pi(n)/U_{\max}$ and $L_\pi(n)/U^*$ (assuming $I^* > 0$).
- **C3 (Computable ratio certificates, §326–§331):** Enumeration ratio $\rho_{\mathrm{cert}} \le r$ (repaired Theorem `thm:cert`(d), enumerating all $\binom{N+|\mathcal{T}|-1}{|\mathcal{T}|-1}$ feasible allocations), combining reference/pairwise bounds (§326), second-order/relative/crossing-safe cell enclosures (§328–§330), and Gamma-reduced box enclosures (§331). Numerical evaluations are float64 measurements with $1 \pm 10^{-12}$ outward widening (not interval arithmetic); any bound whose winning source uses §330 is additionally conditional on $8\times 8$ Gauss–Legendre quadrature moments (§330(e)).
- **C4 (Numerical maps & negative results):** Frozen $K=2$ (61 families, 305 cells/prior) and $K=3$ (600 cells) achieved-information-ratio maps, combined tightness ratio $\rho_{\mathrm{final}}/\hat{r}$ (`min=0.546528`, `median=0.995784`; identical at 6 dp when restricted to non-§330 sources), and explicit negative results ($D \ge 4$ floor, §305 P3 MISS, §330 P4 FAIL). The companion two-stage causal graph discrimination line is deferred and not part of this paper.

## Evidence Map

| Claim | Gate § | Report / Source File | Status |
|---|---|---|---|
| C1 (uniform baseline & counterexample) | §290(a), §292(a), §293 | `docs/P16_GATE.md` §290, §292, §293 | PROVED (PASS) |
| C1 (Fourier & Gamma experiment $\Psi$) | §294, §295, §297 | `docs/P16_GATE.md` §294, §295, §297 | PROVED / OBSERVED (PASS) |
| C1 (infimum-zero & §290(a) limit) | §298(a)–(c) | `docs/P16_GATE.md` §298 | PROVED (PASS) |
| C2 (nonuniform bounds & $U^*$) | §296(a)–(c), §305(a)–(c) | `docs/P16_GATE.md` §296, §305 | PROVED (PASS) |
| C3 (reference, pairwise, cell, enumeration) | §326(a)–(e) | `docs/P16_GATE.md` §326 | PROVED (PASS) |
| C3 (second-order, relative, crossing-safe) | §328(a)–(c), §329(a)–(b), §330(a)–(e) | `docs/P16_GATE.md` §328–§330 | PROVED (PASS; §330(e) quadrature moments) |
| C3 (Gamma reduction & log-box enclosure) | §331(a)–(d) | `docs/P16_GATE.md` §331 | PROVED (PASS) |
| C4 ($K=2$ nonuniform sweep) | §294, §296 | `reports/s-rq2-nonuniform/summary.md`, `results.json` | OBSERVED (P4 MISS: min $0.261980$) |
| C4 ($K=3$ MC sweep & §305 global bound) | §296, §305 | `reports/s-rq2-k3/summary.md`, `reports/s-rq2-k3-global/summary.md` | OBSERVED (P3 MISS: med $0.3107$) |
| C4 ($K=3$ 600-cell progression) | §326–§331 | `reports/s-rq2-small-n-cert{,2,3,4,5,6}/summary.md`, `results.json` | OBSERVED (`cert6` min $0.546528$, med $0.995784$; P4 FAIL) |
| C4 (non-§330 combined restriction) | §326, §328, §329, §331 | `papers/L11/figures/make_data.py` over `cert{,2,3,5}/results.json` | OBSERVED (min $0.546528$, med $0.995784$; $101/600$ §330 wins) |
| Limitation ($R \ge 4$ rounded-lattice) | — | Issue #2358 (closed, not a gate §) | OBSERVED (widths $2.2$–$4.4$, negative) |

## Build

```bash
python -I papers/L11/figures/make_data.py
cd papers/L11 && latexmk -pdf main.tex
cd papers/L11/submission && latexmk -pdf main.tex
```
