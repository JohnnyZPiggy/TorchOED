# P8 / L05 Library Adaptive Radau B2 Inversions: Diagnosis & A1 Candidate Evaluation (#2573)

## Problem and provenance

#2567 (`0fec498d`, `LIBRARY-REORTH-NEEDED`) observed O($10^{-10}$) inverted intervals (`lower > upper`) from `sensor_logdet_bounds(quad_tol=...)` (`_lanczos_logdet_quad_counts`) on the rank-8 frozen base **B2**. Per #2573 and binding **Amendment A1** (02:52 UTC 12-31, "near-breakdown is not exact termination"), Part 1 diagnoses every inverted B2 component, and Part 2 evaluates **F1′** (exact-zero breakdown only + intersection of §337 Radau with `[max(0, G_k - M beta_k^2 / 2), G_k]`, no clamping) and **F2′** (two-pass DGKS reorthogonalisation + F1′ stopping) on all 8 rows of #2567.

- **Script:** `reports/p8-l05-library-ordering/probe.py` (145 lines $\le 150$; measured at git SHA `8b2857c295f846ae58b02f81de60dd4f437c8ac2` on a clean tree), importing `reports/p8-l05-library-adaptive/probe.py` via `importlib`.
- **Host:** `Windows-11-10.0.26300-SP0`, CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, torch `2.15.0+cpu`.
- **Runtime:** wall `80.1491 s`, summed CPU `636.3125 s`.
- **Scope:** `reports/p8-l05-library-ordering/` only (`NO-FIX`: no `src/`, `tests/`, `docs/`, or `CHANGELOG.md` changes; `src/` and `tests/` equal `main`).

## Part 1 — B2 inversion diagnosis

| Metric | Value |
|---|---:|
| Total inverted B2 components (`A` + `Q1..Q49`, $\varepsilon \in \{0.5, 0.1\}$) | 357 |
| Class (i) near-breakdown only ($\beta_k \le 10^{-8} \Lambda$, $\|V^\top V - I\|_\max \le 10^{-8}$) | 349 |
| Class (ii) orthogonality loss only ($\|V^\top V - I\|_\max > 10^{-8}$, $\beta_k > 10^{-8} \Lambda$) | 3 |
| Both near-breakdown and orthogonality loss | 5 |
| Class (iii) other | 0 |
| Wrong end: `lo > truth` / `hi < truth` | 357 / 0 |
| Max inversion `lo - hi` | 4.773e-10 |
| Max wrong-side error vs dense `eigh` truth | 4.745e-10 |

- **Representative inverted component:** `Q1`, $\varepsilon=0.5$, probe `0`, step $k=9$, $\beta_k/\Lambda = 9.852e-13$, $\|V_k^\top V_k - I\|_\max = 2.418e-12$, `lo = 76.476472927125`, `hi = 76.476472927042`, dense `eigh` truth `= 76.476472927039`.
- **Root cause:** On rank-8 B2, at step $k = 9$ the Krylov space includes the zero eigenvalue of $H$, so the Jacobi matrix $T_9$ has $\lambda_{\min}(T_9) \approx 0 \le \text{term\_tol} = 10^{-14}\Lambda$. `_radau_step_bounds` therefore enters its shifted singular-Jacobi branch (`a_lo = -2 * term_tol`, `src/torchoed/solvers/sensor.py` lines 139-152) and solves $(T - a_{\text{lo}} I) x = \beta_k^2 e_k$ at condition number $\sim 10^{14}$. Float64 round-off in that solve and `eigh(Tt)` pushes the Radau lower bound `r_lo` up to $O(10^{-10})$ **above** the Gauss value $G_k$ (and above the dense `eigh` truth). Because F1′ and F2′ intersect `[r_lo, r_hi]` with `[max(0, G_k - M beta_k^2 / 2), G_k]` without clamping, `r_lo > G_k` directly produces an inverted interval (`c_lo = max(r_lo, res_lo) > c_hi = min(r_hi, G_k)`) even under full two-pass DGKS reorthogonalisation.

## Part 2 — 8-row evaluation of A1 candidates (F1′ and F2′)

### Candidate F1′ (residual-bracket intersection + exact-zero breakdown only, no reorthogonalisation)

| Base | $\varepsilon$ | Primary mv | #2567 mv | Ratio | Comp inv | Pair inv | Comp cont viol | Pair cont viol | Comp wfail | Pair wfail | Max comp w | Max pair w | Cap stall | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| B1 | 0.5 | 9456 | 9456 | 1.0000 | 0 | 0 | 0 | 0 | 0 | 0 | 3.101e-02 | 5.374e-02 | 0 | PASS |
| B1 | 0.1 | 10393 | 10393 | 1.0000 | 0 | 0 | 0 | 0 | 0 | 0 | 6.243e-03 | 1.212e-02 | 0 | PASS |
| B2 | 0.5 | 13665 | 13665 | 1.0000 | 310 | 212 | 0 | 0 | 0 | 0 | 3.081e-02 | 4.362e-02 | 0 | FAIL |
| B2 | 0.1 | 13936 | 13936 | 1.0000 | 386 | 316 | 0 | 0 | 0 | 0 | 6.022e-03 | 6.022e-03 | 0 | FAIL |
| L1 | 0.5 | 10733 | 10733 | 1.0000 | 0 | 0 | 0 | 0 | 0 | 0 | 3.125e-02 | 6.054e-02 | 0 | PASS |
| L1 | 0.1 | 11523 | 11523 | 1.0000 | 0 | 0 | 0 | 0 | 0 | 0 | 6.233e-03 | 1.210e-02 | 0 | PASS |
| L2 | 0.5 | 55500 | 55500 | 1.0000 | 0 | 0 | 0 | 0 | 0 | 0 | 3.125e-02 | 6.127e-02 | 0 | PASS |
| L2 | 0.1 | 59763 | 59763 | 1.0000 | 0 | 0 | 0 | 0 | 0 | 0 | 6.238e-03 | 1.215e-02 | 0 | PASS |

### Candidate F2′ (two-pass DGKS reorthogonalisation + F1′ stopping)

| Base | $\varepsilon$ | Primary mv | #2567 mv | Ratio | Comp inv | Pair inv | Comp cont viol | Pair cont viol | Comp wfail | Pair wfail | Max comp w | Max pair w | Cap stall | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| B1 | 0.5 | 9456 | 9456 | 1.0000 | 0 | 0 | 0 | 0 | 0 | 0 | 3.101e-02 | 5.374e-02 | 0 | PASS |
| B1 | 0.1 | 10393 | 10393 | 1.0000 | 0 | 0 | 0 | 0 | 0 | 0 | 6.243e-03 | 1.212e-02 | 0 | PASS |
| B2 | 0.5 | 13665 | 13665 | 1.0000 | 301 | 279 | 0 | 0 | 0 | 0 | 3.081e-02 | 4.362e-02 | 0 | FAIL |
| B2 | 0.1 | 13936 | 13936 | 1.0000 | 335 | 426 | 0 | 0 | 0 | 0 | 6.022e-03 | 6.022e-03 | 0 | FAIL |
| L1 | 0.5 | 10733 | 10733 | 1.0000 | 0 | 0 | 0 | 0 | 0 | 0 | 3.125e-02 | 6.054e-02 | 0 | PASS |
| L1 | 0.1 | 11523 | 11523 | 1.0000 | 0 | 0 | 0 | 0 | 0 | 0 | 6.233e-03 | 1.210e-02 | 0 | PASS |
| L2 | 0.5 | 55500 | 55500 | 1.0000 | 0 | 0 | 0 | 0 | 0 | 0 | 3.125e-02 | 6.127e-02 | 0 | PASS |
| L2 | 0.1 | 59763 | 59763 | 1.0000 | 0 | 0 | 0 | 0 | 0 | 0 | 6.238e-03 | 1.215e-02 | 0 | PASS |

## Status labels

- **PROVED (exact arithmetic):** With orthonormal $V_k$, $0 \le G_k - z^\top \log(X) z \le M \beta_k^2 / 2$ (Architect verification in #2573 A1).
- **OBSERVED:** Both F1′ (`6/8` rows pass) and F2′ (`6/8` rows pass) achieve 0 component and pair containment violations and `1.0000x` matvec ratio on all 8 rows, and 0 inversions on B1, L1, L2, but both retain O($10^{-10}$) inversions on B2 (`310`/`386` component inversions for F1′, `301`/`335` for F2′).
- **CONDITIONAL:** Float64 Lanczos, residual bracket, and `_radau_step_bounds` are without outward rounding and remain subject to §337(d)'s orthogonality caveat.

## Decision and next question

- **Decision:** **NO-FIX** — Part 1 class counts: `349` near-breakdown only, `3` orthogonality loss only, `5` both, `0` other (`357` total, all `lo > truth`). Neither F1′ nor F2′ achieves 0 inversions on all 8 rows without clamping, so by the pre-registered A1 rule no `src/` change is made.
- **Next question:** Because the B2 inversion originates in `_radau_step_bounds`'s `a_lo = -2 * term_tol` shifted-singular solve (outside #2573's `_lanczos_logdet_quad_counts`-only scope), the next step is a scoped `_radau_step_bounds` fix (e.g. omitting the ill-conditioned `a_lo` shift when `ev[:, 0] <= term_tol` and relying on the residual lower bound `max(0, G_k - M beta_k^2 / 2) <= G_k`), alongside [Math] #2576 on float64 certification of the residual bracket.
