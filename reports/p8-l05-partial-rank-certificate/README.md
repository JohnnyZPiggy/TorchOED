# P8 / L05 — §350 Partial-Rank PCG Certificate vs Measured Iterations on L2 (#2592)

## Question
Does the §350(b) PCG certificate, evaluated on the actual spectra of $C = P^{-1/2} A_j P^{-1/2}$, reproduce the measured ordering of PCG iteration counts across $\ell \in \{0, 16, 64, 128, 200\}$ on L2 ($d = 4$ deletions, $a = 0$ additions), and does the #2552 partial-rank slowdown also occur with exact truncation (E)?

## Inputs & Method
- Base: `make_base("L2")` ($n = 1000$, $\operatorname{rank}(N_0) = 200$, $\lambda_1 = 451555.91$), 49 swaps ($r = 4$, seeds `100000 + 10000*3 + 1000*q + j (r=4, j=1..49)`), 8-column RHS $V = \sigma^{-1}[U_{\text{in}}, U_{\text{out}}]$ as in #2552.
- Stopping rule: relative energy-norm error $\|X - X^*\|_{A_j} / \|X^*\|_{A_j} \le \varepsilon = 10^{-8}$ on all 8 columns against dense `torch.linalg.solve(A_j, V)` (cap 2 000).
- Preconditioners: **(E)** exact top-$\ell$ eigenpairs of $N_0$ from `torch.linalg.eigh` (§350); **(R)** randomized `build_nystrom` of #2552 (seed `7000 + ell`).
- Certificate (E only): dense spectrum of $C = P^{-1/2} A_j P^{-1/2}$ on $[\alpha, \beta] = [1, 1 + \lambda_\ell]$ with distinctness/O2 tolerance $10^{-10}\beta$; $K_{\text{cert}}$, $K_{\text{noF}}$ ($F := 1$), and the §350(b) a-priori bound ($h \le 4$, $F \le \max(1, \lambda_1)^4$); for $\ell = 0$, $\min(n, J(\kappa(A_j)))$ (§350(c)). Uncapped $K_{\text{cert}}$ and $K_{\text{noF}}$ (before $\min(n, \cdot)$) are also reported for diagnostics.
- Provenance: `probe.py` git SHA `bb1673ac75771b8235514d3988fe94fcd95a1060`, host `Windows-11-10.0.26300-SP0` / `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, torch `2.15.0+cpu`, wall `39.9876 s`, summed CPU `308.7188 s`.

## Results (49 L2 swaps, median / max)

| $\ell$ | $\lambda_\ell$ | Measured (E) med / max | Measured (R) med / max | $K_{\text{cert}}$ med / max | $K_{\text{noF}}$ med / max | A-priori med / max | $\log_{10} F$ med / max | $K_{\text{cert}}/\text{E}$ med / max | Uncapped $K_{\text{cert}}$ / $K_{\text{noF}}$ med |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.00 | 81.0 / 82 | 81.0 / 82 | 1000.0 / 1000 | 1000.0 / 1000 | 1000.0 / 1000 | 0.00 / 0.00 | 12.35 / 12.50 | 6385 / 6385 |
| 16 | 287155.47 | 125.0 / 126 | 164.0 / 166 | 1000.0 / 1000 | 1000.0 / 1000 | 1000.0 / 1000 | 21.84 / 21.84 | 8.00 / 8.13 | 18597 / 5126 |
| 64 | 126961.88 | 100.0 / 113 | 150.0 / 152 | 1000.0 / 1000 | 1000.0 / 1000 | 1000.0 / 1000 | 20.48 / 20.49 | 10.00 / 10.20 | 11811 / 3410 |
| 128 | 41616.22 | 65.0 / 65 | 103.0 / 104 | 1000.0 / 1000 | 1000.0 / 1000 | 1000.0 / 1000 | 19.01 / 19.07 | 15.38 / 15.38 | 6419 / 1954 |
| 200 | 7306.63 | 8.0 / 8 | 9.0 / 9 | 1000.0 / 1000 | 821.0 / 821 | 1000.0 / 1000 | 18.31 / 18.51 | 125.00 / 125.00 | 2624 / 821 |

## Oracles
- **O1 (soundness):** PASS — 0 excesses > 3, 0 float64 excesses in 1..3 across all 245 (swap, $\ell$) pairs.
- **O2 (§350(a) outlier counts):** PASS — 0 violations (all 196 preconditioned systems have $\le 4$ eigenvalues below $1 - 10^{-10}\beta$ and $0$ above $1 + \lambda_\ell + 10^{-10}\beta$).
- **O3 (§350(d) exact example):** PASS — exact `Fraction` check: $\operatorname{tr}(M) = 7/2$, $\det(M) = 11/4$, $P_{00}(\ell=2) = 5/3$, $\kappa_2/\kappa(B) = 3/5$, numerical eigenvalue max error `0.00e+00` $\le 10^{-14}$.

## Status & Caveats (PROVED / OBSERVED / CONDITIONAL)
- **PROVED (exact arithmetic):** §350(a)–(c) spectrum interlacing, outlier counts, and Chebyshev PCG iteration bounds.
- **OBSERVED:** On L2, exact truncation (E) exhibits the partial-rank slowdown at $\ell \in \{16, 64\}$ (medians `125.0`, `100.0` vs `81.0` at $\ell = 0$), confirming that the #2552 loss is not purely a randomized-sketch artefact. However, (E) and (R) do **not** share the same ordering (`order_E_matches_R = False`): at $\ell = 128$, (E) already beats plain CG (`65.0 < 81.0`) whereas (R) still loses (`103.0 > 81.0`). At $\ell = 200$, both achieve ~9–10× fewer iterations (`8.0` and `9.0`).
- **CONDITIONAL:** All L2 eigenvalues and energy norms are computed in float64 without outward rounding.

## Decision: **CERT-ORDER-ONLY**
- Pre-registered criteria: `order_K_cert_matches_E = True` (by ties: $K_{\text{cert}}$ saturates at the $\min(n, \cdot)$ cap `1000` for every $\ell$), `order_K_noF_matches_E = True` (also matches via ties at `1000` with `821` at $\ell = 200$), `all_med_ratio_le10 = False` (median ratios `12.35`, `15.38`, `125.00` exceed `10` at $\ell \in \{0, 128, 200\}$), O1–O3 all PASS.
- Diagnostic note: before the $\min(n, \cdot)$ cap, uncapped $K_{\text{cert}}$ jumps from `6385` ($\ell = 0$) to `18597` ($\ell = 16$) and `11811` ($\ell = 64$) via $\log_{10} F \in [20.48, 21.84]$ while uncapped $K_{\text{noF}}$ decreases monotonically (`6385 -> 5126 -> 3410 -> 1954 -> 821`), confirming that lower-outlier amplification $F$ qualitatively explains the slowdown even though the Chebyshev bound on $[1, 1 + \lambda_\ell]$ is too loose quantitatively on L2.

## Next Question
Under `CERT-ORDER-ONLY`, rank selection stays empirical; exact-rank Nyström preconditioning (#2591) remains the library recommendation.
