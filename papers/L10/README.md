# L10 — Certified Discrete n-Run and Cost–Information Fronts in Bi-Objective Optimal Design

**Status:** M0 → audit; decision `NARROW` (§271(c) + §262(c); generic sandwich demoted to background); evidence freeze `8baf8bcd`

See [AUDIT.md](AUDIT.md) for the literature search log, closest prior works, independently checked mathematical scope, exact-vs-numerical evidence table, candidate central theorem, component classification, and `NARROW` rationale.

## Evidence Map (frozen at `8baf8bcd7d1f4c5fe6cdbff0fd2a76fcca7a80fd`)

| Claim | Gate § | Merge SHA | File(s) |
|---|---|---|---|
| Entry reuse assessment & exact D–A smoke | — | `b691ac1b` (PR #1794) | `reports/p15-reuse/summary.md` |
| D/A/I concavity, compound gap, $\varepsilon$-constraint duality, oracle | §257 | `2b9d7b6b` (PR #1796) | `docs/P15_GATE.md` (L5–L11) |
| Bi-objective front sandwich & cost-constrained D certificate | §260 | `5fc05a30` (PR #1814) | `docs/P15_GATE.md` (L13–L18) |
| Reproducible D–A Pareto fronts & $n=9$ integer oracle | §257, §260 | `0a5a88eb` (PR #1812) | `reports/p15-front/summary.md` |
| Cost–information front $V(B)$, adaptive D–A ($\delta=9.858\times 10^{-4}$) & cost gap ($8.4391\times 10^{-3}$) | §262 | `18709aa2` (PR #1830) | `docs/P15_GATE.md` (L20–L26), `reports/p15-front/summary.md` |
| Industrial $3^2$ RSM D–I front ($\delta=8.425\times 10^{-4}$) & $n=8$ enum (2 values, 8 designs) | §257, §260 | `de591eee` (PR #1828) | `reports/p15-industrial/summary.md` |
| Robust maximin D–A certificate & front ($\delta=0.007717$) | §264 | `17f71802` (PR #1835) | `docs/P15_GATE.md` (L28–L33), `reports/p15-robust/summary.md` |
| Compound D–E certificate, $U_\varepsilon$ bound & front ($\delta=9.665\times 10^{-4}$) | §266 | `8ba44988` (PR #1847) | `docs/P15_GATE.md` (L35–L40), `reports/p15-de-front/summary.md` |
| Multi-criterion rounding $\log\rho$, integer front $\delta$, cost-normalised bound | §271 | `90d1eeb7` (PR #1904) | `docs/P15_GATE.md` (L42–L49) |
| Studio `/api/pareto` integer runs (ChemReact: PR text only) | §271 | `d853bac3` (PR #1970) | `docs/CAPABILITY_MATRIX.md` (L143) |
