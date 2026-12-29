# L06 — Tangent-Dual Bounds for Standardized A-Optimal Design under Continuous Parameter Uncertainty

**Status:** M0 → audit; decision `NARROW`; evidence freeze `6802bfe8`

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
