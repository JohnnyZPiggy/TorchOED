# Reproducibility & Code Availability — L07 (*Operations Research Letters*)

- **Public repository:** https://github.com/JohnnyZPiggy/TorchOED
- **Frozen evidence cutoff:** `main` at `f50c806d` + full-set CPU audit `reports/l07-fullset-audit/` (M6 revision `f8d60159`; JSPI package `ce4c1e64`, preserved unchanged) + W26 held-out H72 (`reports/w26-heldout/summary.md`, `ecb8040a`). No new experiments were run.

## Gate Verifications, Oracle Tests, and Reports
- **Gates:** `docs/P3_GATE.md` §161, §162, §163–§165, §299, §302, §303/§308, §306, §310, §311, §315, §317, §322–§324, §332, §333 (all `ARCHITECT VERIFICATION: PASS`).
- **Committed `Fraction`/`mpmath` oracle tests:** `tests/test_maximin_rounding.py::test_exact_rounding_table`, `tests/test_maximin_ratio_certified_315.py`, `tests/test_maximin_ratio_certified_a_317.py`, `tests/test_maximin_certified_i.py`, `tests/test_maximin_lazy_certified_311.py`, `tests/test_maximin_screen_i_323.py`.
- **Merged reports:** `reports/l07-fullset-audit/`, `reports/s1-certified-lazy-gpu/`, `reports/s1-maximin-i/`, `reports/s1-maximin-lev-screen/`, `reports/s1-maximin-lev-screen2/`, `reports/s1-maximin-inactive-cert/`, `reports/s1-deletion-308/`, `reports/p3-maximin-active-set-stalls/`, `reports/w26-heldout/`.

## PDF Rebuild Command
```bash
cd papers/L07/submission-orl && latexmk -pdf main.tex
```

## Conditional Floating-Point Scope
All floating-point certificates (Proposition `prop:lazy-env`, Theorem `thm:cert-ratios`) are conditional on Table `tab:fp-assumptions` binary64 assumptions and are not unconditional machine guarantees or directed-rounding interval arithmetic.
