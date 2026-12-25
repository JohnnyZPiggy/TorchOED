# L11 — Loose Information Bounds and Near-Optimal Decisions

**Working title:** *When Loose Information Surrogates Mislead: Skewed-Prior Regret Maps and Two-Stage Causal Graph Discrimination*

**Status:** first full draft in [main.tex](main.tex) (evidence cutoff `f50c806d`); maturity is decided at Architect review.

## Candidate claims (hypotheses, not established contributions)

1. **H1 (Surrogate regret ratio & skewed-prior map):** A computable lower bound on the surrogate-regret (information) ratio $I(n_L)/I^*$ of a Bhattacharyya-surrogate-optimal allocation relative to the exact information-optimal allocation (§296/§298) exposes regimes where the ratio is not bounded away from 0 under skewed priors ($r \to 0$ as $p \to 0$), and characterizes the empirical regret map for $K = 2$ and $K = 3$ Gaussian families.
2. **H2 (Posterior-robust stage-2 rate & global upper bound):** The posterior-robust stage-2 rate objective $F(\xi)$ (§300) for graph discrimination with unknown edge weights is concave and admits a supergradient estimator, and the concave-relaxation global upper bound $U^*$ (§305) certifies $L_\pi(n_L)/U^*$ for $K \ge 2$ candidate graphs.
3. **H3 (Finite-$n$ joint Bhattacharyya bound & MC expected-mass policy):** With shared posterior weight uncertainty across stage-2 units, per-unit Bhattacharyya products fail to bound Bayes error while the joint Bhattacharyya bound $J(n)$ (§309) holds; the Monte Carlo expected-posterior-mass policy `graph_mass_allocation` beats `rate_two_stage` on tanh P16-C5 ($z = +2.08$). Negative results are explicitly retained (#2151 P3 MISS; #2160 P2 MISS).

## Evidence map

| Claim | Gate § | PR | Merge SHA | Report / test path | Status |
|---|---|---|---|---|---|
| H1 | §286, §298 | #2025, #2109 | `cd53c68`, `f76b103` | `docs/P16_GATE.md` §286, §298 (exact infimum-zero proof) | PROVED |
| H1 | — | #1956 | `4bd0ac0` | `reports/p16-discrete-exact/summary.md` (surrogate vs exact discrete) | OBSERVED |
| H1 | §296–§297 | #2096 | `88af029` | `reports/s-rq2-nonuniform/summary.md` (61 families, min $r = 0.261980$; P4 MISS) | OBSERVED |
| H1 | §296 | #2113 | `7a3b587` | `reports/s-rq2-k3/summary.md` ($K = 3$ skewed-prior regret sweep) | OBSERVED |
| H2 | §300 | #2109, #2130 | `f76b103`, `691617a` | `docs/P16_GATE.md` §300; `reports/p16-posterior-rate/` | PROVED / OBSERVED |
| H2 | §305 | #2140, #2151 | `af2b56c`, `4151a53` | `reports/s-rq2-k3-global/summary.md` (600/600 dominate §296; **P3 MISS**: median 0.3107 < 0.35 at $p = 10^{-4}$) | PROVED (bound); OBSERVED (P3 MISS) |
| H2 | §312 | #2188 | `b05431c` | `docs/P16_GATE.md` §312 (nonnegative MC §286 rate and delta-method SE) | PROVED |
| H3 | §309 | #2160 | `af95cde` | `reports/p16-joint-bc/summary.md` (120/120 falsification pass; **P2 MISS** $z = +0.30$ vs `rate_two_stage`) | PROVED (bound); OBSERVED (P2 MISS) |
| H3 | — | #2171, #2190 | `4a44806`, `f594efe` | `reports/p16-mc-mass/summary.md` (`mc_mass_two_stage` $z = +2.08$ vs `rate_two_stage` on tanh C5; fresh-CRN `mc_mass_two_stage − balanced`: $+0.01218 \pm 0.00102$) | OBSERVED |
| H3 | — | PR #2203 (#2180) | *open / under review* | C1–C3 no-loss check for `graph_mass_allocation` | NOT_RUN (pending merge) |

## What M2–M4 still need

- **M2 (Claims & mathematics locked):** Resolve the #2151 P3 tightness gap in skewed-prior small-$N$ $K = 3$ regimes (where $H(\pi)$ and $C_F$ remain loose) via a `[Math]` proposal, or document tightness limitations as a theorem; confirm whether #1964 has any open proof gap beyond §286/§298/§300/§305/§309/§312.
- **M3 (Complete draft):** Short LaTeX draft covering the §298 infimum-zero theorem, §296/§305 regret maps (including #2151 P3 MISS), §300 posterior-robust rate, §309 shared-weight obstruction, and the `mc_mass_two_stage` C5 result with honest uncertainty bounds.
- **M4 (Reproducibility & verification):** Frozen benchmark outcome for PR #2203 (C1–C3 no-loss check) merged to `main`; independent fresh-seed confirmation on a second nonlinear graph family beyond P16-C5 if claiming generalization beyond tanh C5.

## M2 case — plausible distinct contribution

**Claim:** Exact infimum-zero regret analysis for Bhattacharyya surrogates under skewed priors, together with certified posterior-robust and concave-relaxation bounds for two-stage causal graph discrimination, and anytime-valid finite-draw regret certificates (§318/§320) for `graph_mass_allocation`, exposes when loose information surrogates fail and bounds decision regret with explicit negative regimes.

**Closest prior work (from `AUDIT.md`):**
- **Item 6 — Kolchinsky & Tracey (2017):** pairwise-KL upper bounds on mixture entropy for fixed known mixing weights; does not wrap them in an allocation regret certificate or map skewed-prior tightness.
- **Item 9 — Foster et al. (2019):** amortized variational lower bounds on EIG for BOED; maximizes surrogates without certifying worst-case decision regret when bounds are loose under skewed priors.
- **Item 13 — Agrawal et al. (2019):** budgeted causal structure design via submodular MI surrogates; does not optimize posterior-robust KL rates with unknown edge weights (§300) or joint shared-weight error bounds (§309).

**Evidence:**
- §318 certificate ([`docs/P16_GATE.md`](../../docs/P16_GATE.md), PR #2232, `dfd9cff`) and report (PR #2249, `7228d88`).
- §320 tightened certificate ([`docs/P16_GATE.md`](../../docs/P16_GATE.md), PR #2246, `88576cb`).
- §318 vs §320 comparison report (PR #2251, `674f4126`).
- C2/C3 doubling evaluation (PR #2270, `5c2f7aa7`).
- §326 certified small-N regret ratio (PR #2312, `891730b4`): median ρ_cert / r̂ 0.401 at $p = 10^{-4}$.
- §328 second-order and relative cell enclosures (PR #2323, `1dcde55e`): median ρ_cert / r̂ 0.757 at $p = 10^{-4}$, D = 2 median relative width 0.0026, ρ_cert ≤ r̂ + 3·se_r in 600/600.
- §329 prior-independent relative cell enclosure (PR #2336, `162430ff`): applies to 72.6 % of final D = 2 cells, medians unchanged; Q4′ (ii) width 8.56e-2 → 6.24e-2 at 2^16 cells (negative result for the 600-cell table).
- §330 crossing-safe second-order enclosure (PR #2350, `e6cb74f7`): contains the 16 × 16 Gauss–Legendre reference on 200/200 check cubes (min slack 0.073 of the width); Q4′ (ii) width 6.24e-2 → 6.44e-3 at 2^16 cells; at a D = 2 budget of 2^14 (CPU cap) all 700 enclosures hit the budget, so tightness on the 600 cells is not yet shown.

**What is NOT yet shown:**
- Certified tightness on the D ≥ 4 cells: the 5 worst cells by ρ_cert / r̂ (0.196–0.284) all have D ∈ {4, 8}, where only L_π and F are active ([Math] #2331).
- C2/C3 $\varepsilon = 0.02$ rows are `NOT_RUN` at the cap (#2270).
- P2 MISS in #2160 (`z = +0.30` vs `rate_two_stage`).

## Manuscript map

| Item | Gate § / Report source | Math Issue | Status |
|---|---|---|---|
| Definition 1–2 (model, $I$, $L_\pi$, $r$) | `docs/P16_GATE.md` §290, §293, §296, §305, §326 | #2039, #2056, #2060, #2107, #2288 | PASS |
| Fourier integral eq. (1) | `docs/P16_GATE.md` §294 | #2057 | PASS |
| Theorem 1 (infimum-zero regret ratio) | `docs/P16_GATE.md` §298(a)–(c) | #2092 | PASS |
| Table 1 (§290(a) finite-$p$ ratios + limit) | `docs/P16_GATE.md` §298(c)–(d) | #2092 | PASS |
| Proposition 1 (nonuniform bounds & cert.) | `docs/P16_GATE.md` §296(a)–(c) | #2060 | PASS |
| Theorem 2 (ref., pairwise, first-order cell) | `docs/P16_GATE.md` §326(a)–(d) | #2288 | PASS |
| Proposition 2 (second-order, relative, crossing-safe) | `docs/P16_GATE.md` §328(a)–(c), §329(a)–(b), §330(a)–(d) | #2308, #2328 | PASS (Q4 FAIL unused) |
| Proposition 3 (Gamma reduction & boxes) | `docs/P16_GATE.md` §331(a)–(c) | #2331 | PASS |
| Lemma 1 (maxima & intersections) | elementary (2-line proof in text) | — | PROVED |
| Table 2 ($K=2$ sweep, exact quadrature) | `reports/s-rq2-nonuniform/summary.md` | — | PR #2096 (`88af029`) |
| Table 3 ($K=3$ sweep + §296/§305 bounds) | `reports/s-rq2-k3/summary.md`, `reports/s-rq2-k3-global/summary.md` | — | PR #2113 (`7a3b587`), PR #2151 (`4151a53`) |
| Table 4 (`cert6` overall, by $D$, by $p$) | `reports/s-rq2-small-n-cert6/summary.md` | — | PR #2362 (`f50c806`) |
| Table 5 (`cert6` source counts) | `reports/s-rq2-small-n-cert6/summary.md` | — | PR #2362 (`f50c806`) |
| Table 6 (`cert6` worst 10 cells) | `reports/s-rq2-small-n-cert6/summary.md` | — | PR #2362 (`f50c806`) |
| Table 7 (reproducibility ledger) | all 9 `reports/s-rq2-*/summary.md` + `git log` | — | cutoff `f50c806d` |
| Table 8 (Appendix B provenance) | `docs/P16_GATE.md` + Issue #83 | #2039–#2358 | PASS |
