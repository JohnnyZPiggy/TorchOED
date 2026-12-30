# P13 / L08 Certified Minimax-Regret vs Minimax-Absolute-Risk Probe (#2532)

## Question

For a fixed equal-cost pool $E = \{d, e\}$ (`pool_size = 2`, `equal_cost = True`, $c_d = c_e = 0$) and TV ambiguity set $I$, how often does the certified minimax-regret choice $\arg\min_d G_d$, where $G_d = \max_{e \in E} W(d, e)$ ($W(d, d) = 0$), strictly differ from the certified minimax-absolute-risk choice $\arg\min_d V_d$ ($V_d = \max_{p \in I} R_d(p)$)?

## Inputs and provenance

- **Script:** `reports/p13-l08-minimax-regret/probe.py` (measured at git SHA `9a0a164f5c8e54b88005f148de96eaa1f19a2e5c`, stacked on PR #2531)
- **Rational example (exact, delegate):** $K = 2$, 0–1 loss (`utility = torch.eye(2)`), nominal prior `(1/2, 1/2)`, TV radius `1/2`, $P_d = ((2/3, 1/3), (1/3, 2/3))$, $P_e = ((1, 0), (2/3, 1/3))$, costs `0`.
- **Bounded subset of #2522:** imported `rand_instance` and `solve_instance_radii` from `reports/p13-l08-multistate-rankings/probe.py`; $K = 3$ seeds `34400..34449` (50 instances), $K = 4$ seeds `34550..34574` (25 instances), TV radii $j/10$ for $j = 1 \dots 10$ (`500` pairs for $K = 3$, `250` pairs for $K = 4$). Equal costs $c_d = c_e = 0$ are enforced regardless of the instance's sampled costs.
- **Host:** `Windows-11-10.0.26300-SP0`, CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD` (AMD Ryzen 7 4800H), Python `3.14.6`, torch `2.15.0+cpu`, SciPy `1.18.1`
- **Runtime:** wall `417.1750 s`, summed CPU `3097.7031 s`
- **Scope:** `src/` and `tests/` equal the PR #2531 head (`6726d0302ece5df1539ced1ef3c7aec4274e433a`).

## Method and sign mapping

- **Sign mapping:** Both `robust_risk_difference` and `robust_evsi` convert `utility` to nonnegative opportunity loss `loss = utility.amax(dim=0, keepdim=True) - utility`. For 0–1 loss (`utility = torch.eye(2)`), `loss` is the standard 0–1 loss; for #2522 loss matrices $L$ (zero diagonal, positive off-diagonal), `utility = -L` has column maximum `0`, so `loss == L` identically. Consequently, `robust_risk_difference(prior, P_d, P_e, ...)` returns `[lower, upper]` directly bracketing $W(d, e)$ and `[value_lower, value_upper]` directly bracketing $M(d, e) = V_d - V_e$, while `robust_evsi(prior, [P_d, P_e], ...)` returns per-experiment brackets `[lower[0..1], upper[0..1]]` directly for $V_d$ and $V_e$ (no sign flip required).
- **Certified brackets:** $G_d \in [\max(0, L_{de}), \max(0, U_{de})]$, $G_e \in [\max(0, L_{ed}), \max(0, U_{ed})]$; absolute-risk brackets $[L_{V_d}, U_{V_d}]$ and $[L_{V_e}, U_{V_e}]$ from `robust_evsi`.
- **Classification:** Regret choice is strict if $U(G_{\mathrm{winner}}) < L(G_{\mathrm{other}})$; absolute choice is strict if $U(V_{\mathrm{winner}}) < L(V_{\mathrm{other}})$. Pairs where both are strict are classified as **strict diff** or **strict agree**; remaining pairs are **tie** if $|V_d^{\mathrm{LP}} - V_e^{\mathrm{LP}}| \le 10^{-12}$ or $|G_d^{\mathrm{LP}} - G_e^{\mathrm{LP}}| \le 10^{-12}$, else **unresolved**.

## Results (pool size 2, equal costs $c_d = c_e = 0$)

### K = 3 (50 instances × 10 radii = 500 pairs)

| Radius | Pairs (`n`) | Strict diff | Strict agree | Tie | Unresolved |
|---|---:|---:|---:|---:|---:|
| 0.1 | 50 | 1 (2.00%) | 35 (70.00%) | 14 (28.00%) | 0 (0.00%) |
| 0.2 | 50 | 2 (4.00%) | 38 (76.00%) | 10 (20.00%) | 0 (0.00%) |
| 0.3 | 50 | 3 (6.00%) | 40 (80.00%) | 7 (14.00%) | 0 (0.00%) |
| 0.4 | 50 | 1 (2.00%) | 43 (86.00%) | 6 (12.00%) | 0 (0.00%) |
| 0.5 | 50 | 3 (6.00%) | 41 (82.00%) | 6 (12.00%) | 0 (0.00%) |
| 0.6 | 50 | 2 (4.00%) | 42 (84.00%) | 6 (12.00%) | 0 (0.00%) |
| 0.7 | 50 | 3 (6.00%) | 41 (82.00%) | 6 (12.00%) | 0 (0.00%) |
| 0.8 | 50 | 3 (6.00%) | 41 (82.00%) | 6 (12.00%) | 0 (0.00%) |
| 0.9 | 50 | 3 (6.00%) | 41 (82.00%) | 6 (12.00%) | 0 (0.00%) |
| 1.0 | 50 | 3 (6.00%) | 41 (82.00%) | 6 (12.00%) | 0 (0.00%) |
| **Total** | **500** | **24 (4.80%)** | **403 (80.60%)** | **73 (14.60%)** | **0 (0.00%)** |

### K = 4 (25 instances × 10 radii = 250 pairs)

| Radius | Pairs (`n`) | Strict diff | Strict agree | Tie | Unresolved |
|---|---:|---:|---:|---:|---:|
| 0.1 | 25 | 1 (4.00%) | 15 (60.00%) | 9 (36.00%) | 0 (0.00%) |
| 0.2 | 25 | 1 (4.00%) | 18 (72.00%) | 6 (24.00%) | 0 (0.00%) |
| 0.3 | 25 | 2 (8.00%) | 19 (76.00%) | 4 (16.00%) | 0 (0.00%) |
| 0.4 | 25 | 2 (8.00%) | 18 (72.00%) | 5 (20.00%) | 0 (0.00%) |
| 0.5 | 25 | 2 (8.00%) | 18 (72.00%) | 5 (20.00%) | 0 (0.00%) |
| 0.6 | 25 | 2 (8.00%) | 18 (72.00%) | 5 (20.00%) | 0 (0.00%) |
| 0.7 | 25 | 1 (4.00%) | 19 (76.00%) | 5 (20.00%) | 0 (0.00%) |
| 0.8 | 25 | 1 (4.00%) | 19 (76.00%) | 5 (20.00%) | 0 (0.00%) |
| 0.9 | 25 | 1 (4.00%) | 19 (76.00%) | 5 (20.00%) | 0 (0.00%) |
| 1.0 | 25 | 1 (4.00%) | 19 (76.00%) | 5 (20.00%) | 0 (0.00%) |
| **Total** | **250** | **14 (5.60%)** | **182 (72.80%)** | **54 (21.60%)** | **0 (0.00%)** |

## Oracles

- **O1 (rational example, exact knot oracle + library within $10^{-8}$):** `PASS` (`exact_ok = True`, `max_lib_err = 9.58e-13`).
  - Exact (`Fraction`): $V_d = 1/3$, $V_e = 2/5$, $M = -1/15$, $W(d,e) = 1/9$, $W(e,d) = 1/15$, $G_d = 1/9$, $G_e = 1/15$ (minimax absolute risk $\to d$, minimax regret $\to e$).
  - Library brackets: `W_de = [0.111111111111, 0.111111111111]`, `W_ed = [0.066666666667, 0.066666666668]`, `M = [-0.066666666668, -0.066666666666]`, `V_d = [0.333333333333, 0.333333333334]`, `V_e = [0.400000000000, 0.400000000001]`.
- **O2 (independent LP containment for $W(d,e), W(e,d), V_d, V_e$ on all 750 pairs, tol $10^{-9}\max(1, |v|)$):** `PASS` (`fail = None`, `non_optimal = 0`).
- **O3 (LP sanity $W(d,e) + W(e,d) \ge 0$ on all 750 pairs):** `PASS` (`min(W_de + W_ed) = -6.66e-16`).

## Claims

- **PROVED (exact rational example + `docs/P13_GATE.md` §334 (h)–(k)):** Under equal-cost 0–1 loss on $K = 2$ with TV radius $1/2$, $V_d = 1/3 < 2/5 = V_e$ while $G_d = 1/9 > 1/15 = G_e$, so minimax absolute risk selects $d$ while minimax regret selects $e$.
- **OBSERVED (numerical):** Across the 500 $K = 3$ pairs (`pool_size = 2`, equal costs), strict certified differences occur in `24/500` (`4.80%`), strict agreements in `403/500` (`80.60%`), ties in `73/500` (`14.60%`), and `0` unresolved. Across the 250 $K = 4$ pairs, strict certified differences occur in `14/250` (`5.60%`), strict agreements in `182/250` (`72.80%`), ties in `54/250` (`21.60%`), and `0` unresolved.

## Decision and next question

- **Decision:** **NOT-RELEVANT** ($K = 3$ strict certified differences `24/500 = 4.80% < 5.00%`, O1–O3 PASS; note $K = 4$ is `14/250 = 5.60%`). Decision-relevant under this specific minimax-regret benchmark only; not proof that W is universally preferable.
- **Next question:** Per the decision rule for **NOT-RELEVANT**, close the P13/L08 $W$-vs-$M$ selection thread.
