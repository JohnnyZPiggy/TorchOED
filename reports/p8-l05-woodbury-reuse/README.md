# P8/L05 Probe: §357 Woodbury Carried-Solve Drift Along a 20-Step L2 Swap Search (#2619)

## Question and Method

In #2607 (`ce8a33c0`), SP runs one fresh Nyström-preconditioned (`precond_rank = 200`) shared block PCG solve per swap step. Gate **§357** (`docs/P8_GATE.md`, [Math] #2594) establishes that updating an inexact solve $X$ after an accepted rank-$2r$ swap via $X \leftarrow X - X_Y M$ ($H = J + Y^\top X_Y$, $M = H^{-1} Y^\top X$) gives the exact residual recursion $E_1 = E_0(I - SM)$ and chaining bound $\|E_t\|_F \le \|E_0\|_F \prod_j (1 + \|S_j\|_2 \|M_j\|_2)$, while finite-precision formation requires explicitly recomputing $Z - A_t X_t$ for each step's active columns (§357(d)).

We test **Method W** (one initial solve of all $m = 2000$ columns $Z_{\text{all}} = \sigma^{-1} U$ at $t = 0$ with `_nystrom_precond` rank 200, seed 7200, and `_block_pcg` at `cg_tol = 1e-8`, followed solely by §357(a) updates and explicit per-step residual recomputations with `_bracket_348`) paired along SP's 20-step trajectory on **L2** for $r \in \{1, 4\}$.

## Provenance and Environment

- **Measured `probe.py` git SHA:** `08ed1e0be9603934783317ed1800cac8c16f0bcb` (run from clean tree; `main` base `f3096677e8bf52858ec55aeda14a84b85178b450`)
- **Host:** `Windows-11-10.0.26300-SP0`, CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, `torch_threads = 8`
- **Versions:** Python `3.14.6`, PyTorch `2.15.0+cpu`
- **Timing:** wall `65.3453` s, summed CPU `502.5156` s
- **Seeds:** precond `7200`, O2 columns `2619`, candidates `200000 + 10000*1 + 1000*r + t`

## Summary by Swap Size $r$

| $r$ | Steps | $t^*$ | Last median width W/SP | W/SP swap agree | False imp. | Max cont. err | Cum. mv W | Cum. mv SP | mv W/SP | Wall W (s) | Wall SP (s) |
|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20 | none | 0.0000 | 20/20 | 0 | 7.649e-10 | 10011 | 11244 | 0.890 | 2.7814 | 3.4918 |
| 4 | 20 | none | 2.5464 | 20/20 | 0 | 8.950e-10 | 14457 | 29028 | 0.498 | 3.3900 | 5.5942 |

## Per-Step Trajectory: L2, $r = 1$ (initial PCG iterations `cg0 = 3`)

| $t$ | Cert W/SP | Med width W/SP | Max width W/SP | Agree | $\|E_t\|_F$ | §357(c) bound | $\mathrm{cond}(H)$ | $b_{\min}$ | Cum. mv W | Cum. mv SP |
|---:|:---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| 0 | 49/49 | — | — | yes | 2.957e-07 | 2.957e-07 | 1.582e+09 | 2.205e-05 | 8293 | 572 |
| 1 | 49/49 | 0.0000 | 0.1111 | yes | 3.331e-07 | 3.491e-02 | 1.542e+09 | 2.052e-05 | 8385 | 1140 |
| 2 | 49/49 | 0.0000 | 0.0000 | yes | 3.747e-07 | 4.200e+03 | 1.316e+09 | 2.159e-05 | 8477 | 1708 |
| 3 | 49/49 | 0.0000 | 0.0025 | yes | 4.191e-07 | 4.704e+08 | 1.249e+09 | 2.064e-05 | 8564 | 2256 |
| 4 | 49/49 | 0.0000 | 0.0000 | yes | 4.522e-07 | 5.669e+13 | 1.493e+09 | 2.044e-05 | 8657 | 2828 |
| 5 | 49/49 | 0.0000 | 0.0000 | yes | 4.800e-07 | 6.243e+18 | 1.730e+09 | 2.040e-05 | 8747 | 3388 |
| 6 | 49/49 | 0.0000 | 0.0004 | yes | 5.527e-07 | 7.516e+23 | 1.586e+09 | 2.215e-05 | 8842 | 3968 |
| 7 | 49/49 | 0.0000 | 0.9678 | yes | 5.719e-07 | 9.163e+28 | 1.186e+09 | 2.079e-05 | 8931 | 4524 |
| 8 | 49/49 | 0.0000 | 0.0000 | yes | 5.869e-07 | 9.445e+33 | 1.763e+09 | 2.096e-05 | 9022 | 5088 |
| 9 | 49/49 | 0.0000 | 0.1409 | yes | 6.055e-07 | 1.207e+39 | 1.569e+09 | 2.029e-05 | 9116 | 5664 |
| 10 | 49/49 | 0.0000 | 0.0006 | yes | 6.152e-07 | 1.489e+44 | 1.532e+09 | 1.968e-05 | 9206 | 6224 |
| 11 | 49/49 | 0.0000 | 0.0718 | yes | 6.230e-07 | 1.700e+49 | 1.221e+09 | 2.011e-05 | 9298 | 6792 |
| 12 | 49/49 | 0.0000 | 0.0432 | yes | 6.447e-07 | 1.885e+54 | 1.654e+09 | 2.021e-05 | 9387 | 7348 |
| 13 | 49/49 | 0.0000 | 0.0000 | yes | 6.630e-07 | 2.418e+59 | 1.320e+09 | 2.022e-05 | 9476 | 7904 |
| 14 | 49/49 | 0.0000 | 4.5580 | yes | 6.670e-07 | 2.644e+64 | 1.635e+09 | 1.929e-05 | 9569 | 8476 |
| 15 | 49/49 | 0.0000 | 0.0000 | yes | 6.721e-07 | 3.287e+69 | 1.448e+09 | 2.002e-05 | 9661 | 9044 |
| 16 | 49/49 | 0.0000 | 0.0000 | yes | 6.838e-07 | 3.773e+74 | 1.808e+09 | 2.024e-05 | 9749 | 9596 |
| 17 | 49/49 | 0.0000 | 0.1208 | yes | 6.881e-07 | 4.451e+79 | 1.233e+09 | 1.930e-05 | 9839 | 10156 |
| 18 | 49/49 | 0.0000 | 0.0556 | yes | 6.915e-07 | 4.836e+84 | 1.208e+09 | 2.032e-05 | 9925 | 10700 |
| 19 | 49/49 | 0.0000 | 0.0882 | yes | 7.047e-07 | 5.655e+89 | 1.684e+09 | 1.970e-05 | 10011 | 11244 |

## Per-Step Trajectory: L2, $r = 4$ (initial PCG iterations `cg0 = 3`)

| $t$ | Cert W/SP | Med width W/SP | Max width W/SP | Agree | $\|E_t\|_F$ | §357(c) bound | $\mathrm{cond}(H)$ | $b_{\min}$ | Cum. mv W | Cum. mv SP |
|---:|:---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| 0 | 49/49 | — | — | yes | 2.957e-07 | 2.957e-07 | 1.874e+09 | 1.902e-05 | 8509 | 1436 |
| 1 | 49/49 | 0.0000 | 3.2023 | yes | 3.975e-07 | 4.018e-02 | 2.424e+09 | 1.817e-05 | 8820 | 2880 |
| 2 | 49/49 | 0.0000 | 0.2938 | yes | 4.723e-07 | 5.708e+03 | 1.947e+09 | 1.772e-05 | 9134 | 4336 |
| 3 | 49/49 | 0.0000 | 0.0004 | yes | 5.314e-07 | 7.392e+08 | 2.136e+09 | 1.696e-05 | 9440 | 5760 |
| 4 | 49/49 | 0.0000 | 0.1779 | yes | 6.961e-07 | 1.095e+14 | 2.620e+09 | 1.674e-05 | 9756 | 7224 |
| 5 | 49/49 | 0.0000 | 0.0597 | yes | 7.373e-07 | 1.472e+19 | 2.143e+09 | 1.855e-05 | 10062 | 8648 |
| 6 | 49/49 | 0.0000 | 0.0087 | yes | 7.757e-07 | 2.218e+24 | 2.323e+09 | 1.739e-05 | 10374 | 10096 |
| 7 | 49/49 | 0.0000 | 0.0178 | yes | 8.101e-07 | 3.406e+29 | 2.665e+09 | 1.737e-05 | 10692 | 11568 |
| 8 | 49/49 | 0.0000 | 92.6552 | yes | 8.654e-07 | 5.734e+34 | 2.003e+09 | 1.587e-05 | 11011 | 13044 |
| 9 | 49/49 | 0.0000 | 6.0391 | yes | 8.878e-07 | 7.918e+39 | 2.559e+09 | 1.757e-05 | 11320 | 14480 |
| 10 | 49/49 | 0.0000 | 0.0007 | yes | 9.263e-07 | 1.235e+45 | 2.543e+09 | 1.668e-05 | 11638 | 15952 |
| 11 | 49/49 | 0.1488 | 5088.0000 | yes | 9.935e-07 | 1.874e+50 | 1.942e+09 | 1.680e-05 | 11947 | 17388 |
| 12 | 49/49 | 0.5633 | 215.0000 | yes | 1.034e-06 | 2.556e+55 | 2.276e+09 | 1.708e-05 | 12263 | 18852 |
| 13 | 49/49 | 0.0000 | 0.0345 | yes | 1.050e-06 | 4.093e+60 | 2.885e+09 | 1.584e-05 | 12579 | 20316 |
| 14 | 49/49 | 5.9907 | 3082.0000 | yes | 1.119e-06 | 6.815e+65 | 2.058e+09 | 1.694e-05 | 12891 | 21764 |
| 15 | 49/49 | 9.8119 | 9001.5000 | yes | 7.740e-04 | 9.838e+70 | 2.286e+09 | 1.733e-05 | 13204 | 23216 |
| 16 | 49/49 | 0.0320 | 1.4044 | yes | 7.659e-04 | 1.524e+76 | 2.044e+09 | 1.717e-05 | 13510 | 24640 |
| 17 | 49/49 | 0.2828 | 327.5556 | yes | 7.533e-04 | 2.013e+81 | 2.153e+09 | 1.606e-05 | 13829 | 26116 |
| 18 | 49/49 | 1.9468 | 387.0000 | yes | 7.363e-04 | 2.693e+86 | 2.139e+09 | 1.670e-05 | 14146 | 27584 |
| 19 | 49/49 | 2.5464 | 574.4000 | yes | 7.221e-04 | 3.693e+91 | 2.265e+09 | 1.620e-05 | 14457 | 29028 |

## Oracles (O1–O4)

- **O1 (containment & 0 false improvements):** **PASS** — max containment error `8.950e-10` (tolerance `1e-9 * max(1, |truth|)`), `0` false improvements across both $r$.
- **O2 (§357(a) one-step check on L2, $r = 4$, $t = 0 \to 1$, 50 random columns):** **FAIL** — `||E1_exp - E0(I - SM)||_F = 5.184e-08` vs tolerance `1.003e-12` (`1e-8 * ||E0||_F + 1e-12`, with `||E0||_F = 2.957e-07`). The small-solve residual term contributes `||YJ(HM - B)||_F = 3.336e-09`; the remaining discrepancy is the §357(d) float64 formation rounding term $-A_1 \delta X$ in forming $\tilde X = X - X_Y M$ under ill-conditioned L2 (`cond(H) = 1.874e+09`).
- **O3 (reproduction of #2607 first 8 steps):** **PASS** — $r = 1$: accepted sequence match `True`, matvecs `4524` vs ref `4524`; $r = 4$: accepted sequence match `True`, matvecs `11568` vs ref `11568`.
- **O4 (§357(e) exact `Fraction` witness):** **PASS** — `M = (2/5, 1/5)`, `E1 = (-1/5, 2/5)`.

## Epistemic Status (PROVED / OBSERVED / CONDITIONAL)

- **PROVED:** Exact Woodbury residual recursion $E_1 = E_0(I - SM)$ and chaining upper bound (§357(a)–(c), verified in `Fraction` by O4).
- **CONDITIONAL:** Float64 §348 brackets from explicitly recomputed residuals $Z - A_t X_t$ (§357(d), without outward rounding); O2 shows that float64 formation error $-A_1 \delta X$ (`5.184e-08`) exceeds the spec's O2 tolerance (`1.003e-12`) on ill-conditioned L2 even at step $t = 0 \to 1$.
- **OBSERVED:** Along 20 SP steps on L2 (`cg_tol = 1e-8`), W certifies 49/49 candidates at every step ($t^* = \text{none}$) with 20/20 ($r=1$) and 20/20 ($r=4$) swap agreement and 0 containment violations, while $\|E_t\|_F$ grows from `2.957e-07` to `7.047e-07` ($r=1$) and `7.221e-04` ($r=4$) (the a-priori §357(c) product bound reaches `3.693e+91`). At $r = 1$, initialising all 2000 columns costs 8200 matvecs (`mv W/SP = 0.890 > 0.5`); at $r = 4$, `mv W/SP = 0.498` meets the matvec bar but the last-step median width ratio reaches `2.546 > 2.0` (`max = 574.4`).

## Pre-Registered Decision and Next Question

- **Decision:** **`NO-GO`** — under the pre-registered rule, O2 fails due to §357(d) float64 formation rounding on L2; independently of O2, $r = 1$ misses the $\le 0.5\times$ matvec bar (`0.890`) and $r = 4$ misses the $\le 2.0$ last-step median width ratio bar (`2.546`).
- **Next question:** Because full-$m$ initialisation ($m = 2000$) dominates the matvec budget for small $r$ and carried-solve float64 drift widens $r = 4$ brackets past $2\times$ by $t = 19$, unrefreshed full-matrix Woodbury reuse is not competitive with fresh SP on L2. The next question is either (a) selective/lazy column caching with periodic warm-started PCG refresh when $\|E_t\|$ crosses a threshold, or (b) closing the Woodbury reuse line on these bases and keeping fresh `sensor_swap_bounds_batch` solves.
