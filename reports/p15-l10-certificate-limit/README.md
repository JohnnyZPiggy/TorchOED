# P15 / L10 Certificate-Limit Probe (#2530)

## Question

PR #2526 showed that with exact per-$\lambda$ integer optima $O$, median $\delta_{\mathrm{true}}$ drops to `0.0021`, while the certified §271(c) bound $\delta(O)$ stays at `0.0696`. This probe splits $\delta(O)$ into:
1. **Continuous-relaxation term** ($\delta_a - \delta_b$): `compound_design` upper bounds $u^\mathrm{cont}$ vs exact enumerated integer upper bounds $u^\mathrm{int}$ on $\Lambda_0$.
2. **Finite-$\Lambda$ grid term** ($\delta_b - \delta_c(5)$): 11 weights ($\Lambda_0$) vs 321 nested weights ($\Lambda_5$).
3. **Hull-edge residual** ($\delta_c(5) - \delta_{\mathrm{true}}^O(5)$): looseness intrinsic to weighted-sum support-function certificates $\{z : \lambda \cdot z \le u_\lambda\}$ over hull edges between extreme supported points (numerical lower limit $\delta_{\mathrm{hull}}$).

## Inputs and provenance

- **Script:** `reports/p15-l10-certificate-limit/probe.py` (measured at git SHA `4970f6d3ea3ba1e8344db17fa0091ddb82726f99`)
- **Instances:** 77 open F2/F4 instances from `reports/p15-l10-local-exchange/results.json` (seeds `F2`: `7100..7149`, `F4`: `7200..7249`)
- **Nested grids:** $\Lambda_k = \mathrm{linspace}(0, 1, 10 \cdot 2^k + 1)$ for $k = 0 \dots 5$ (11, 21, 41, 81, 161, 321 weights)
- **Host:** `Windows-11-10.0.26300-SP0`, CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD` (AMD Ryzen 7 4800H), Python `3.14.6`, torch `2.15.0+cpu`
- **Runtime:** wall `84.3594 s`, summed CPU `673.7031 s`
- **Scope:** `src/` and `tests/` are unchanged relative to `main`.

## Split summary (medians across open instances)

| Group | Count | `delta_a` | `delta_b` | `delta_c(5)` | `delta_hull` | `delta_true^O(0)` | `delta_true^O(5)` | Relax (`a-b`) | Grid (`b-c5`) | Residual (`c5-true5`) | `c5 <= hull+1e-6` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Combined (all open) | 77 | 0.069618 | 0.028073 | 0.026939 | 0.026875 | 0.002059 | 0.000701 | 0.037878 | 0.000904 | 0.017834 | 2/77 |
| F2_n4 | 12 | 0.101004 | 0.025417 | 0.024132 | 0.024078 | 0.000000 | 0.000000 | 0.069888 | 0.000962 | 0.019228 | 0/12 |
| F2_n6 | 23 | 0.064899 | 0.030369 | 0.028731 | 0.028694 | 0.003961 | 0.003961 | 0.031620 | 0.000904 | 0.018069 | 0/23 |
| F4_n5 | 21 | 0.076765 | 0.025474 | 0.025439 | 0.025362 | 0.002151 | 0.000701 | 0.050347 | 0.000748 | 0.017831 | 2/21 |
| F4_n7 | 21 | 0.046098 | 0.030119 | 0.029806 | 0.029764 | 0.002016 | 0.000000 | 0.018028 | 0.001167 | 0.017767 | 0/21 |

## Nested-grid progression $\delta_c(k)$ (medians)

| Group | `k=0` (11) | `k=1` (21) | `k=2` (41) | `k=3` (81) | `k=4` (161) | `k=5` (321) |
|---|---:|---:|---:|---:|---:|---:|
| Combined (all open) | 0.028073 | 0.027559 | 0.027396 | 0.026939 | 0.026939 | 0.026939 |
| F2_n4 | 0.025417 | 0.025095 | 0.024415 | 0.024275 | 0.024205 | 0.024132 |
| F2_n6 | 0.030369 | 0.030369 | 0.029280 | 0.028837 | 0.028837 | 0.028731 |
| F4_n5 | 0.025474 | 0.025474 | 0.025474 | 0.025474 | 0.025474 | 0.025439 |
| F4_n7 | 0.030119 | 0.030119 | 0.030119 | 0.030003 | 0.029806 | 0.029806 |

## Oracles

- **O1 (validity, $\delta \ge \delta_{\mathrm{true}} - 10^{-12}$):** `PASS` (min slack `0.00e+00`)
- **O2 (reproduction of #2526 `delta_O` within $10^{-9}$):** `PASS` (`77/77` instances, max abs error `0.00e+00` on Windows / torch `2.15.0+cpu`)
- **O3 (monotonicity, $\delta_c(k+1) \le \delta_c(k) + 10^{-12}$ and $\delta_b \le \delta_a + 10^{-12}$):** `PASS` (max violation `0.00e+00`)
- **O4 (hull-edge lower limit, $\delta_c(5) \ge \delta_{\mathrm{hull}} - 10^{-6}$):** `PASS` (min slack `0.00e+00`)

## Claims

- **PROVED (committed gate `docs/P15_GATE.md` §271(a)–(c)):** $\delta$ is a valid covering-gap upper bound for any finite $\Lambda \ni 0, 1$, any valid upper bounds $u_\lambda \ge \max_\eta \Phi_\lambda(\eta)$, and any finite $n$-run point set; adding weights or points cannot increase $\delta$.
- **OBSERVED (numerical):** On the 77 open F2/F4 instances, replacing $u^\mathrm{cont}$ with exact $u^\mathrm{int}$ cuts median $\delta$ from `0.069618` to `0.028073` (median relaxation term `0.037878`), while refining $\Lambda$ from 11 to 321 weights reduces it only to `0.026939` (median grid term `0.000904`), nearly matching the numerical hull-edge floor $\delta_{\mathrm{hull}} = 0.026875$ (`2/77` instances within `1e-6` of $\delta_{\mathrm{hull}}$). Meanwhile median $\delta_{\mathrm{true}}^O(5) = 0.000701$, giving ratio $\mathrm{median}\,\delta_c(5) / \mathrm{median}\,\delta_{\mathrm{true}}^O(5) = 38.42 \ge 5$.

## Decision and next question

- **Decision:** **CERTIFICATE-LIMITED** (`median delta_c(5) = 0.026939 >= 5 * median delta_true^O(5) = 0.003506`, ratio `38.42`, O1–O4 PASS).
- **Next question:** A non-scalarised (box / $\varepsilon$-constraint) certificate for the gap between consecutive extreme points (`[Math]`, extending #2525 Q1′).
