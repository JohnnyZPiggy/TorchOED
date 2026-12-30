# L06 M6 Technical Review Response (`#2548`)

**Paper:** L06 (`papers/L06/main.tex`) · **Freeze:** `6802bfe8` · **Date:** 2026-12-30 UTC
**Venue-fit decision:** **FIT** for *Operations Research Letters* (ORL); details and official URLs in [`AUDIT.md`](AUDIT.md) §6.

## Review Items (R1–R7)

| Item | Status | Gate / Source Basis | Changes in `papers/L06/` |
|---|---|---|---|
| **R1 — proof assumptions** | **PASS** | `docs/P9_GATE.md` §285 (L346–349), §289 (L355–358), §313 (L373–376); `AUDIT.md` §3 | Checked all 6 statements (`lem:duality`, `prop:num`, `prop:fixedz`, `thm:bound`, `thm:order`, `thm:cubic`). In `main.tex`: added explicit no-regularity validity clause to `thm:bound` (L91); explicitly labelled `thm:order` as a local expansion on $R \le R_0$ with observed (unbounded) constants (L95); preserved `rem:proxy` documenting the numerical proxy $w_i > 10^{-9}$ (L103–104). |
| **R2 — exact diagonal example** | **PASS** | `docs/P9_GATE.md` §289(e) (L359); `AUDIT.md` §3 (L44–45) | Re-derived by hand and exact `Fraction` below (`40000/9801`, `40400/9801`, ratio `100/101`). In `main.tex` (L129–131): added exact ratio `100/101`, explicitly distinguished literal implemented (b)/(c) denominator `4/[1 + (6 + 4R + R^2)R^2]` from cancellation-aware specialisation `4/(1 + h^2)^2`, and stated neither equals combined $L_{A2}$. |
| **R3 — real arithmetic vs float64** | **PASS** | `docs/P9_GATE.md` §289(e) (L359), §313(d)–(e) (L377–378); `reports/p9-box-a-285/summary.md` (L18–24) | In `main.tex` §`sec:num` (L126, L133–135, L152–154): labelled all theorems as exact real arithmetic and every numerical statement (except exact diagonal oracle) as float64 observation / CONDITIONAL (grid-sampled $H \times 1.01$, not outward-rounded); verified `% src:` comment on every numerical line; omitted PR-only `box_maximin_design` box counts (#2079, #2201) from Table 1 while citing their PR-only status. |
| **R4 — finite-grid reference $m_G$** | **PASS** | `docs/P9_GATE.md` §313(e) (L378); `#2464` | Verified every reference minimum in `main.tex` (L135–149, L152, L163) is named $m_G$, explicitly an upper bound on the continuum infimum $m$; relabelled fitted exponents/slopes as gap-against-$m_G$ (L135, L152). |
| **R5 — scope of §313** | **PASS** | `docs/P9_GATE.md` §313(a)–(c),(e) (L373–378) | In `main.tex` (L20, L26, L109, L162, L167): explicitly framed $L_{A3}$ as an optional supporting refinement (cubic-remainder lower bound, no cubic-convergence claim, general-$d$ $Q_{\min}$ relaxation untested). |
| **R6 — literature** | **PASS** | Crossref API (2026-12-30 UTC): `10.1007/0-387-31610-8`, `10.1016/j.jspi.2004.06.017`, `10.1016/j.jspi.2005.05.006`; `AUDIT.md` §1–§2 | Added 3 Crossref-verified Melas rows to `AUDIT.md` §1 and entry 11 to §2 (`references.bib` already contained all 3 exact DOIs). In `main.tex` §1 (L26) and §8 (L167): explicitly distinguished (i) Melas, (ii) Duarte–Sagnol–Wong (2018), (iii) Pukelsheim (2006) & SIP frameworks; stated contribution as **plausibly distinct** (not exhaustive novelty) and disclaimed any universal fixed-dual gap floor (Example~\ref{ex:diag}, L71). |
| **R7 — L07 overlap** | **PASS** | `papers/L07/main.tex`; `AUDIT.md` §2 item 9 | Added dedicated paragraph `\paragraph{Relation to finite-scenario certificates (L07).}` in `main.tex` §8 (L171–172) and updated `AUDIT.md` §2 item 9: L07 certifies finite scenario sets (screening, binary64 envelopes), L06 certifies continuous parameter boxes; no shared theorem and no L06 statement is a special case of an L07 result. |

## R2 Exact `Fraction` Verification (Inline Script & Output)

```python
from fractions import Fraction
h = Fraction(1, 10)
phi_w = 2 / (1 + h) ** 2 + 2 / (1 - h) ** 2
phi_star = (1 / (1 + h) + 1 / (1 - h)) ** 2
ratio = phi_star / phi_w
R = h
lit_den = Fraction(4, 1) / (1 + (6 + 4 * R + R ** 2) * R ** 2)
canc_den = Fraction(4, 1) / (1 + h ** 2) ** 2
assert phi_star == Fraction(40000, 9801)
assert phi_w == Fraction(40400, 9801)
assert ratio == Fraction(100, 101) == 1 / (1 + h ** 2)
assert lit_den <= canc_den <= phi_star
```

Observed output:
```text
h=1/10 phi_star=40000/9801 phi_w=40400/9801 ratio=100/101 1/(1+h^2)=100/101
lit_den=40000/10641 (3.75904520) canc_den=40000/10201 (3.92118420) phi_star=4.08121620
R2_FRACTION_PASS
```
