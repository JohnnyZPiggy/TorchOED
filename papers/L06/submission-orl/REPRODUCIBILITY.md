# Reproducibility & Code Availability — L06 (*Operations Research Letters*)

- **Public repository:** https://github.com/JohnnyZPiggy/TorchOED
- **Frozen evidence cutoff:** `main` at `6802bfe8dd4c15a0b1115badfc09e13e21dabd03` (M6 review #2548 / PR #2555 merged at `2f679239`). No new experiments were run.

## Gate Verifications, Oracle Tests, Reports, and Exact Merged SHAs
- **§215 first-order A-box bound baseline:** `docs/P9_GATE.md` §215 (`f79abf0`, PR #1513).
- **§285 fixed-dual A-box bound & $O(R)$ loss counterexample:** `docs/P9_GATE.md` §285, `src/torchoed/certificates/robust.py`, `tests/test_box_a_bound_285.py` (`3b93cda4`, PR #2042).
- **§285 vs §215 Michaelis–Menten report:** `reports/p9-box-a-285/summary.md` (`74873bd`, PR #2045).
- **§289 tangent-dual A-box bound $L_{A2}$ & diagonal oracle:** `docs/P9_GATE.md` §289, `src/torchoed/certificates/robust.py`, `tests/test_box_a_bound_289.py` (`8086c913`, PR #2044).
- **§289 wired into `box_maximin_design` (box counts PR text only; omitted from Table 1):** `src/torchoed/solvers/maximin.py`, `tests/test_box_a_bound_289.py` (`cf1b363a`, PR #2079).
- **§313 cubic-remainder A-box bound $L_{A3}$ & MM $k=6,8,10$ oracle:** `docs/P9_GATE.md` §313, `src/torchoed/certificates/robust.py`, `tests/test_box_a_bound_313.py` (`fee85a2c`, PR #2189).
- **§313 wired into `box_maximin_design` (box counts PR text only; omitted from Table 1):** `src/torchoed/solvers/maximin.py`, `tests/test_box_maximin_cubic_313.py` (`b76f042b`, PR #2201).
- **M5 provenance clarification (`m_G` vs continuous infimum `m`):** `papers/L06/main.tex` (`2e067d46`, PR #2464).
- **M6 technical review R1–R7 & ORL FIT decision:** `papers/L06/REVIEW_RESPONSE.md`, `papers/L06/AUDIT.md` §6, `papers/L06/main.tex` (`2f679239`, PR #2555 / #2548).

## PDF Rebuild Command
```bash
cd papers/L06/submission-orl && latexmk -pdf main.tex
```

## Real-Arithmetic vs Floating-Point Scope
All theorems (`lem:duality`, `prop:num`, `prop:fixedz`, `thm:bound`, `thm:order`, `thm:cubic`) hold in exact real arithmetic. Every numerical value in Section 6 other than the exact rational diagonal oracle is a float64 observation (CONDITIONAL, not an outward-rounded interval enclosure; grid-sampled $H \times 1.01$ in §289(e)).
