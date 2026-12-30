# L06 — Tangent-Dual Bounds for Standardized A-Optimal Design under Continuous Parameter Uncertainty

**Status:** M6 technical review complete (R1–R7); ORL venue fit: **FIT** (see [REVIEW_RESPONSE.md](REVIEW_RESPONSE.md) and [AUDIT.md](AUDIT.md) §6)

See [AUDIT.md](AUDIT.md) for the literature search log, mathematical scope check, exact-vs-numerical table, candidate theorem, and `NARROW` rationale.

## Evidence Map (frozen at `6802bfe8dd4c15a0b1115badfc09e13e21dabd03`)

| Claim | Gate § | Merge SHA | File(s) |
|---|---|---|---|
| First-order A-box bound baseline ($O(R)$) | §215 | `f79abf0` (PR #1513) | `docs/P9_GATE.md`, `src/torchoed/certificates/robust.py` |
| Second-order fixed-dual A-box bound & $O(R)$ loss counterexample | §285 | `3b93cda4` (PR #2042) | `docs/P9_GATE.md`, `src/torchoed/certificates/robust.py`, `tests/test_box_a_bound_285.py` |
| §285 vs §215 MM 5/5 vs 4/5 certified boxes, fixed-$Z$ slope 1.055 | §285 | `74873bd` (PR #2045) | `reports/p9-box-a-285/summary.md` |
| Tangent-dual A-box bound $L_{A2}$, local $O(R^2)$ cancellation, diagonal oracle | §289 | `8086c913` (PR #2044) | `docs/P9_GATE.md`, `src/torchoed/certificates/robust.py`, `tests/test_box_a_bound_289.py` |
| §289 wired into `box_maximin_design` (box counts PR text only) | §289 | `cf1b363a` (PR #2079) | `src/torchoed/solvers/maximin.py`, `tests/test_box_a_bound_289.py`, `docs/CAPABILITY_MATRIX.md` |
| Cubic-remainder A-box bound $L_{A3}$ & MM $k=6,8,10$ oracle | §313 | `fee85a2c` (PR #2189) | `docs/P9_GATE.md`, `src/torchoed/certificates/robust.py`, `tests/test_box_a_bound_313.py` |
| §313 wired into `box_maximin_design` (box counts PR text only) | §313 | `b76f042b` (PR #2201) | `src/torchoed/solvers/maximin.py`, `tests/test_box_maximin_cubic_313.py`, `docs/CAPABILITY_MATRIX.md` |

## Manuscript Map

| Section | Gate § | Source file(s) |
|---|---|---|
| §1 Introduction | §215, §285, §289, §313 | `papers/L06/AUDIT.md` |
| §2 Setting and duality | §215, §285(b), §289(b) | `docs/P9_GATE.md` L251, L346–348, L356 |
| §3 Baselines & counterexample | §215(c), §285(a)–(c) | `docs/P9_GATE.md` L254, L347–349 |
| §4 Main result ($L_{A2}$, $O(R^2)$) | §289(a)–(d) | `docs/P9_GATE.md` L355–358; `src/torchoed/certificates/robust.py` L1278–1299, L1527–1585 |
| §5 Cubic-remainder refinement ($L_{A3}$) | §313(a)–(c), (e) | `docs/P9_GATE.md` L374–378 |
| §6 Numerical illustration | §285, §289(e), §313(d) | `docs/P9_GATE.md` L359, L377; `reports/p9-box-a-285/summary.md` L18–24; `papers/L06/AUDIT.md` L45 |
| §7 Limitations & negative results | §289(d), §313(d)–(e) | `docs/P9_GATE.md` L358, L377–378; `papers/L06/AUDIT.md` §3–§4 |
| §8 Related work | — | `papers/L06/AUDIT.md` §1–§2; metadata checked 2026-12-29 UTC via DOI (`10.1016/j.jspi.2004.06.017`, `10.1016/j.jspi.2005.05.006`, `10.1007/0-387-31610-8`, `10.1016/j.csda.2017.09.008`, `10.1016/j.jspi.2005.06.006`) |
