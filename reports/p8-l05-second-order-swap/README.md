# P8 / L05 Second-Order ([Math] #2499) vs First-Order (§338) Swap Brackets (#2533)

## Question

On the frozen $r = 4$ swap neighbourhoods of bases `B1, B2, L1, L2`, how many CG iterations (and total matvecs, including explicit residual recomputations) does the **second-order** bracket of [Math] #2499 Q1 need to certify $\Psi(w') - \Psi(w)$ to difference width $\le \varepsilon / 8$ compared to the **first-order** §338(b) bracket, and is the saving $\ge 2\times$ on `L1` and `L2` at both $\varepsilon \in \{0.5, 0.1\}$?

## Inputs and provenance

- **Script:** `reports/p8-l05-second-order-swap/probe.py` (measured at git SHA `cb133145c5f4da754378d3730e591daaa816e2f3`)
- **Bases:** `B1, B2, L1, L2` imported from `reports/p8-l05-lowrank-differences/probe.py` (`make_base`)
- **Swaps:** 49 swap neighbours per base at $r = 4$, seeds `100000 + 10000*f + 1000*q + j (r=4, j=1..49)` (matching `reports/p8-l05-radau-brackets/probe.py`); $A = I + \sigma^{-2} U_{S \setminus R} U_{S \setminus R}^\top$; $\varepsilon \in \{0.5, 0.1\}$ (target difference width $\le \varepsilon/8$).
- **Host:** `Windows-11-10.0.26300-SP0`, CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD` (AMD Ryzen 7 4800H), Python `3.14.6`, torch `2.15.0+cpu`
- **Runtime:** total wall `16.1762 s`, total summed CPU `113.2656 s`; small-matrix bracket arithmetic wall `6.8954 s`, summed CPU `54.6875 s`.
- **Scope:** `src/` and `tests/` equal `main`.

## Math used ([Math] #2499 Q1, §338(b), Amendment A1)

- **Scale convention:** $\sigma^{-1}$-scaled RHS $V_{\mathrm{in}} = \sigma^{-1} U_D$, $V_{\mathrm{out}} = \sigma^{-1} U_R$ (4 columns each, 8 columns total; $M = I + G$).
- **Explicit residual:** $R = V - A X$ recomputed every CG iteration $t$ (16 column matvecs per iteration: 8 for CG step $AP$ + 8 for explicit residual $AX$).
- **First-order (§338(b)):** $\hat G = \tfrac12(V^\top X + X^\top V)$, $\tilde R_{ab} = \max(\|v_a\| \rho_b, \|v_b\| \rho_a)$, $\eta = \|\tilde R\|_F$, $\ell_1 = \sum_i \log\max(1, \hat\mu_i - \eta)$, $u_1 = \sum_i \log(\hat\mu_i + \eta)$.
- **Second-order ([Math] #2499 Q1):** $C = V^\top X + X^\top V - X^\top A X$ (symmetrized), $G = C + R^\top A^{-1} R$, $C \preceq G \preceq C + \|R\|_2^2 I \preceq C + \|R\|_F^2 I$ ($A \succeq I$). With $\mu_i = \lambda_i(I + C)$: $\ell_2 = \sum_i \log\max(1, \mu_i)$, $u_2(\mathrm{Frob}) = \sum_i \log(\mu_i + \|R\|_F^2)$, $u_2(\mathrm{spec}) = \sum_i \log(\mu_i + \|R\|_2^2)$.
- **Structured second-order (Amendment A1 diagnostic):** $u_{\mathrm{mat}} = \log\det(I + C + R^\top R)$ with unchanged $\ell_2$, valid since $C + R^\top A^{-1} R \preceq C + R^\top R \preceq C + \|R\|_2^2 I \preceq C + \|R\|_F^2 I$.
- **Difference interval:** $[\ell_{\mathrm{in}} - u_{\mathrm{out}}, u_{\mathrm{in}} - \ell_{\mathrm{out}}]$.

## Primary comparison: first-order (§338) vs scalar second-order ([Math] #2499)

| Base | `eps` | `t1` med / max | `t2` (Frob) med / max | `t2` (spec) med / max | `mv1` | `mv2` (Frob) | `mv1/mv2` | `mv1/mv2s` | `w1` med | `w2` med | Cap (1/2/2s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | 0.5 | 5 / 5 | 5 / 5 | 5 / 5 | 3920 | 3888 | 1.008 | 1.012 | 1.862e-12 | 0.0 | 0/0/0 |
| B1 | 0.1 | 5 / 5 | 5 / 5 | 5 / 5 | 3920 | 3920 | 1.000 | 1.000 | 1.862e-12 | 0.0 | 0/0/0 |
| B2 | 0.5 | 5 / 5 | 5 / 5 | 5 / 5 | 3920 | 3920 | 1.000 | 1.000 | 3.754e-10 | 0.0 | 0/0/0 |
| B2 | 0.1 | 5 / 5 | 5 / 5 | 5 / 5 | 3920 | 3920 | 1.000 | 1.000 | 3.754e-10 | 0.0 | 0/0/0 |
| L1 | 0.5 | 10 / 10 | 6 / 6 | 5 / 6 | 7840 | 4704 | 1.667 | 1.849 | 4.775e-02 | 2.629e-02 | 0/0/0 |
| L1 | 0.1 | 12 / 12 | 7 / 7 | 6 / 6 | 9408 | 5488 | 1.714 | 2.000 | 7.230e-03 | 4.068e-03 | 0/0/0 |
| L2 | 0.5 | 63 / 64 | 49 / 49 | 48 / 48 | 49456 | 38320 | 1.291 | 1.329 | 5.322e-02 | 4.269e-02 | 0/0/0 |
| L2 | 0.1 | 68 / 69 | 51 / 52 | 50 / 51 | 53504 | 40032 | 1.337 | 1.367 | 1.103e-02 | 1.073e-02 | 0/0/0 |

## Supplementary A1 diagnostic: structured $u_{\mathrm{mat}} = \log\det(I + C + R^\top R)$

| Base | `eps` | `t_mat` med | Censored | `mv_mat` | `mv1/mv_mat` | `w_mat` at `t2` med | `w2` at `t2` med |
|---|---:|---:|---:|---:|---:|---:|---:|
| B1 | 0.5 | 5 | 0/49 | 3856 | 1.017 | 0.0 | 0.0 |
| B1 | 0.1 | 5 | 0/49 | 3888 | 1.008 | 0.0 | 0.0 |
| B2 | 0.5 | 5 | 0/49 | 3920 | 1.000 | 0.0 | 0.0 |
| B2 | 0.1 | 5 | 0/49 | 3920 | 1.000 | 0.0 | 0.0 |
| L1 | 0.5 | 5 | 0/49 | 3920 | 2.000 | 6.551e-03 | 2.629e-02 |
| L1 | 0.1 | 6 | 0/49 | 4704 | 2.000 | 1.014e-03 | 4.068e-03 |
| L2 | 0.5 | 46 | 0/49 | 36208 | 1.366 | 1.070e-02 | 4.269e-02 |
| L2 | 0.1 | 49 | 0/49 | 38416 | 1.393 | 2.655e-03 | 1.073e-02 |

## Oracles

- **O1 (containment at every recorded iterate for first-order, scalar Frobenius, scalar spectral; tol $10^{-9}\max(1, |\text{truth}|)$):** `PASS` (`fail = None`).
- **O2 (identity $\|G - C - R^\top A^{-1} R\|_{\max} / \max(1, \|G\|_{\max}) \le 10^{-9}$ at $t = 3$, swap $j = 1$ per base):** `PASS` (`max_rel_err = 2.60e-14`).
- **O3 (§338(d) exact solve + #2499 Fraction hand example):** `PASS` (`err_338d = 1.11e-16`, `hand_2499_exact = True`).
- **O4 (A1 diagnostic: structured containment + $u_{\mathrm{mat}} \le u_2(\mathrm{spec}) \le u_2(\mathrm{Frob})$ at every recorded iterate):** `PASS` (`fail = None`).
- **O5 (A1 exact Fraction example, $A = \mathrm{diag}(2,2,2,2,4)$):** `PASS` (`w_struct = 0.125163`, `w_scalar = 0.539614`, `ratio = 0.231949`).

## Claims

- **PROVED (exact algebra, [Math] #2499 Q1 & A1):** In exact arithmetic, $G = C + R^\top A^{-1} R$ and $C \preceq G \preceq C + R^\top R \preceq C + \|R\|_2^2 I \preceq C + \|R\|_F^2 I$ whenever $A \succeq I$, yielding valid lower/upper log-det brackets with $u_{\mathrm{mat}} \le u_2(\mathrm{spec}) \le u_2(\mathrm{Frob})$.
- **CONDITIONAL (numerical implementation):** Float64 arithmetic without outward rounding is CONDITIONAL; O1–O5 all passed with zero containment or ordering violations across all 4 bases $\times$ 49 swaps.
- **OBSERVED:** On `L1`, scalar second-order (Frobenius) saves `1.667x` ($\varepsilon = 0.5$) and `1.714x` ($\varepsilon = 0.1$) matvecs (spectral: `1.849x` and `2.000x`; structured A1: `2.000x` and `2.000x`). On `L2`, scalar second-order (Frobenius) saves `1.291x` ($\varepsilon = 0.5$) and `1.337x` ($\varepsilon = 0.1$) matvecs (spectral: `1.329x` and `1.367x`; structured A1: `1.366x` and `1.393x`). On `B1`/`B2`, CG converges to machine precision in 5 steps for both brackets (`1.000x–1.008x`).
- **Binding mechanism:** On ill-conditioned `L2`, the **CG residual decay rate** (the ~45–50-iteration Krylov plateau before residuals enter rapid decay) binds rather than the Gram eigenvalue spread: even the structured $I + C + R^\top R$ bound cuts width at $t_2$ by ~4x (matching $r = 4$) yet saves only 2–3 additional iterations (`46` vs `49` at $\varepsilon = 0.5$, `49` vs `51` at $\varepsilon = 0.1$).

## Decision and next question

- **Decision:** **NO-GO** (`L1` ratios `1.667`, `1.714` and `L2` ratios `1.291`, `1.337` are all `< 2.0`; O1–O3 PASS; A1 diagnostic O4–O5 PASS).
- **Next question:** Because the CG residual decay rate on ill-conditioned $A$ binds (leaving even the structured second-order bracket at `1.29x–1.39x` on `L2`), keep §338's first-order bracket as the default and look to preconditioning or Krylov recycling across swaps if further matvec reduction on `L2` is needed.
