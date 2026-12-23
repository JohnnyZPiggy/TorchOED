# L11 — Loose Information Bounds and Near-Optimal Decisions

**Working title:** *When Loose Information Surrogates Mislead: Skewed-Prior Regret Maps and Two-Stage Causal Graph Discrimination*

**Status:** Current maturity **M0** (evidence exists). **Proposed maturity: M1** (literature reviewed — verified 14 closest prior works with DOIs/arXiv IDs, claim-by-claim verdicts, and gap statement). The Architect decides M1 at review.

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
