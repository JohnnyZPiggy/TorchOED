# P8 / L05 Research Probe: Deterministic Capacitance Brackets of Low-Rank Log-Det Differences vs Probe Counts

## 1. Question
When candidate designs $w_j$ differ from $w_0$ in $r$ swapped sensors ($2r$ changed columns), $D_j = T(w_j) - T(w_0)$ ($T(w) = \log\det(I + H(w))$) is the log-determinant of a $2r \times 2r$ capacitance matrix and can be bracketed deterministically from matrix-free CG solves with $A = I + H_0$. How many operator applications $M_{\text{det}}(\tau^*)$ does a deterministic regret-$\varepsilon$ certificate cost compared with the smallest probe count $P_{\text{lb}} = \min(s_{\text{cheb}}, s_{\text{bern}}, s_{\text{pair,oracle}})$ of `#2489`, and at what changed-column count $m^*$ would the two costs cross?

## 2. Inputs (Frozen, float64, CPU)
- **B1, B2**: `make_case("B1")`, `make_case("B2")` from `reports/p8-l05-paired-differences/probe.py` ($n=50, m=80, k=8$, seeds `5051/5052` and `5053/5054`), $r \in \{1, 2, 4, 8\}$.
- **L1**: $n=1000, m=2000, k=200$, $U = \text{randn}(2000,1000)^\top/\sqrt{1000}$ (seed `5061`), $\sigma^2=0.1$, $w_0$ seed `5062`, $r \in \{1, 4, 16, 64\}$.
- **L2**: $n=1000, m=2000, k=200$, $U = \text{diag}(\text{logspace}(0,-4,1000)^{1/2}) G^\top$ (seed `5063`), $\sigma^2=10^{-3}$, $w_0$ seed `5064`, $r \in \{1, 4, 16, 64\}$.
- **Neighbours**: $N = 50$ ($w_0$ and 49 swaps with seed `100000 + 10000*f + 1000*q + j`), $\delta = 0.05$, $\varepsilon \in \{0.5, 0.1\}$.

## 3. Facts & Method
- **F1** (matrix determinant lemma; Harville, *Matrix Algebra from a Statistician's Perspective*, 1997, §18.1; Fedorov 1972): $D_j = \sum_a \log|c_a| + \log|\det(C^{-1} + G)|$, where $G = V^\top A^{-1} V$ and $C = \text{diag}(+\sigma^{-2},\dots,-\sigma^{-2})$.
- **F2** (Weyl; Bhatia, *Matrix Analysis*, 1997, Cor. III.2.6): $|\lambda_i(\hat E) - \lambda_i(E)| \le \|\hat E - E\|_2 \le \|\hat E - E\|_F$.
- **F3** ($A \succeq I$): with explicit true residual $\rho_b = \|u_b - A\tilde x_b\|$ recomputed at `probe.py:71`, $|\hat G_{ab} - G_{ab}| \le R_{ab} = \max(\|u_a\|\rho_b, \|u_b\|\rho_a)$ and $\eta_j = \|R\|_F$. When $\min_i |\hat\lambda_i| > \eta_j$, $D_j \in [L_j, U_j]$ with $L_j = \sum\log|c_a| + \sum\log(|\hat\lambda_i| - \eta_j)$, $U_j = \sum\log|c_a| + \sum\log(|\hat\lambda_i| + \eta_j)$.
- **Solver**: matrix-free $Av = v + \sigma^{-2} U_S(U_S^\top v)$ on the union $\mathcal{C}$ of changed columns, fresh CG per $\tau \in \{10^{-2}, \dots, 10^{-12}\}$ (`max_iter=2000`), counting all CG iterations and true-residual checks in $M_{\text{det}}(\tau^*)$ and cumulative matvecs.

## 4. Results (`probe.py` commit `7ee66a09`, wall `539.9185 s`, CPU `4278.2656 s`)
Host: `Windows-11-10.0.26300-SP0`, CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, torch `2.15.0+cpu`.

| Base | $r$ | $\varepsilon$ | $|\mathcal{C}|$ | $\tau^*$ | $M_{\text{det}}$ | Cum. matvecs | $P_{\text{lb}}$ | $\rho_{\text{det}}$ | $m^*$ | Cert. regret | True regret |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | 1 | 0.5 | 45 | `1e-05` | `487` | `1902` | `2486350` | `1.959e-04` | `229744.9` | `0.0000` | `0.0000` |
| B1 | 1 | 0.1 | 45 | `1e-05` | `487` | `1902` | `62158728` | `7.835e-06` | `5743619.6` | `0.0000` | `0.0000` |
| B1 | 2 | 0.5 | 66 | `1e-05` | `718` | `2814` | `4696834` | `1.529e-04` | `431742.4` | `0.0000` | `0.0000` |
| B1 | 2 | 0.1 | 66 | `1e-05` | `718` | `2814` | `117420849` | `6.115e-06` | `10793559.9` | `0.0000` | `0.0000` |
| B1 | 4 | 0.5 | 74 | `1e-05` | `806` | `3164` | `4809753` | `1.676e-04` | `441590.2` | `0.0000` | `0.0000` |
| B1 | 4 | 0.1 | 74 | `1e-05` | `806` | `3164` | `120122951` | `6.710e-06` | `11028658.0` | `0.0000` | `0.0000` |
| B1 | 8 | 0.5 | 80 | `1e-05` | `872` | `3423` | `4972947` | `1.753e-04` | `456233.7` | `0.0000` | `0.0000` |
| B1 | 8 | 0.1 | 80 | `1e-05` | `872` | `3423` | `124200788` | `7.021e-06` | `11394567.7` | `0.0000` | `0.0000` |
| B2 | 1 | 0.5 | 46 | `1e-08` | `522` | `3502` | `4357225` | `1.198e-04` | `383970.0` | `0.0005` | `0.0000` |
| B2 | 1 | 0.1 | 46 | `1e-09` | `534` | `4036` | `108930611` | `4.902e-06` | `9383535.8` | `0.0005` | `0.0000` |
| B2 | 2 | 0.5 | 62 | `1e-09` | `725` | `5464` | `7442371` | `9.742e-05` | `636451.0` | `0.0039` | `0.0000` |
| B2 | 2 | 0.1 | 62 | `1e-09` | `725` | `5464` | `186059251` | `3.897e-06` | `15911273.9` | `0.0039` | `0.0000` |
| B2 | 4 | 0.5 | 74 | `1e-09` | `867` | `6538` | `9171087` | `9.454e-05` | `782768.7` | `0.0335` | `0.0000` |
| B2 | 4 | 0.1 | 74 | `1e-10` | `883` | `7421` | `229110266` | `3.854e-06` | `19200633.8` | `0.0148` | `0.0000` |
| B2 | 8 | 0.5 | 80 | `1e-10` | `956` | `8035` | `9054777` | `1.056e-04` | `757721.9` | `0.0625` | `0.0000` |
| B2 | 8 | 0.1 | 80 | `1e-11` | `996` | `9031` | `226203562` | `4.403e-06` | `18168960.8` | `0.0067` | `0.0000` |
| L1 | 1 | 0.5 | 93 | `1e-03` | `1026` | `1813` | `315984` | `3.247e-03` | `28641.8` | `0.1788` | `0.0000` |
| L1 | 1 | 0.1 | 93 | `1e-04` | `1245` | `3058` | `7899589` | `1.576e-04` | `590089.8` | `0.0240` | `0.0000` |
| L1 | 4 | 0.5 | 315 | `1e-05` | `5079` | `15610` | `1234963` | `4.113e-03` | `76592.5` | `0.0336` | `0.0000` |
| L1 | 4 | 0.1 | 315 | `1e-05` | `5079` | `15610` | `30874063` | `1.645e-04` | `1914811.9` | `0.0336` | `0.0000` |
| L1 | 16 | 0.5 | 819 | `1e-06` | `15467` | `57407` | `4851623` | `3.188e-03` | `256900.4` | `0.0737` | `0.0000` |
| L1 | 16 | 0.1 | 819 | `1e-06` | `15467` | `57407` | `121290557` | `1.275e-04` | `6422510.3` | `0.0737` | `0.0000` |
| L1 | 64 | 0.5 | 1678 | `1e-07` | `36363` | `156342` | `18875727` | `1.926e-03` | `871035.7` | `0.1045` | `0.0000` |
| L1 | 64 | 0.1 | 1678 | `1e-08` | `39885` | `196227` | `471893151` | `8.452e-05` | `19852995.0` | `0.0116` | `0.0000` |
| L2 | 1 | 0.5 | 91 | `1e-10` | `10435` | `62424` | `6623003` | `1.576e-03` | `57756.9` | `0.1913` | `0.0000` |
| L2 | 1 | 0.1 | 91 | none | none | none | 165575055 | none | none | none | none |
| L2 | 4 | 0.5 | 309 | none | none | none | 26009554 | none | none | none | none |
| L2 | 4 | 0.1 | 309 | none | none | none | 650238850 | none | none | none | none |
| L2 | 16 | 0.5 | 831 | none | none | none | 98584628 | none | none | none | none |
| L2 | 16 | 0.1 | 831 | none | none | none | 2464615690 | none | none | none | none |
| L2 | 64 | 0.5 | 1702 | none | none | none | 323378556 | none | none | none | none |
| L2 | 64 | 0.1 | 1702 | none | none | none | 8084463890 | none | none | none | none |

## 5. Oracles
- **O1 (PASS):** exact dense-solve F1 identity max relative error `1.374e-09` ($\le 10^-8$) across all bases, $r$, and $j$.
- **O2 (PASS):** `0` validity violations ($D_j \in [L_j - 10^-9, U_j + 10^-9]$) across every base, $r$, $\varepsilon$, $j$, and margin-passing $\tau$.
- **O3 (PASS):** $\lambda_{\min}(A) = 1.0$ via small-side Gram matrix $U_S^\top U_S$ on all four bases (dense `eigh(H_0)` values: B1 `0.999999999999826`, B2 `0.999999999998337`, L1 `0.999999999999989`, L2 `0.999999999868933` where $\|H_0\|_2 \approx 4.52 \times 10^5$ gives $O(\epsilon_{\text{mach}}\|H_0\|_2)$ nullspace noise). Explicit true residual $\rho_b$ entering $\eta_j$ is recomputed at `probe.py:71`.
- **O4 (PASS):** B1/B2 $T(w_0)$ match `#2489` (`make_case`) to `2.061e-13` (B1) and `6.679e-13` (B2) ($\le 10^-12$).

## 6. Status Lines
- **PROVED:** Under F1–F3, whenever $\min_i |\hat\lambda_i(C^{-1}+\hat G)| > \eta_j$ and $\max_j (U_j - L_j)/2 \le \varepsilon/2$, the midpoint argmax $\hat j$ has regret $\le \varepsilon$ (exact arithmetic).
- **OBSERVED:** On `25/32` rows (all B1, B2, L1 rows plus L2 $r=1, \varepsilon=0.5$), deterministic capacitance brackets certify regret $\le \varepsilon$ with $\rho_{\text{det}} \in [3.854e-06, 4.113e-03]$ (crossover $m^* \in [28641.8, 19852995.0]$) and true regret `0.0000`. On `7/32` rows (L2 $r=1, \varepsilon=0.1$ and all L2 $r \in \{4, 16, 64\}$), no $\tau \ge 10^{-12}$ satisfies both the Weyl margin and half-width $\le \varepsilon/2$.
- **CONDITIONAL:** Float64 arithmetic (not interval/outward-rounded certificates); random `randn` bases are host-specific (Windows torch `2.15.0+cpu`).

## 7. Decision: **MIXED**
Falsification rule requires $\rho_{\text{det}} \le 0.01$ on all 32 rows for `DET-DOMINATES`. While `25/32` rows achieve $\rho_{\text{det}} \le 4.113e-03$ ($>240\times$ cheaper than $P_{\text{lb}}$), `7` L2 rows (`L2 r=1 eps=0.1`, `L2 r=4,16,64` at both $\varepsilon$) fail to pass the Weyl margin / half-width threshold at $\tau \ge 10^-12$.

**Next question:** On ill-conditioned steep-spectrum problems (`L2`, $\sigma^2 = 10^{-3}$, $\|H_0\|_2 \approx 4.5 \times 10^5$), the failure is driven by the **Weyl margin / float64 CG residual floor** (unpreconditioned CG cannot reduce $\rho_b$ below $O(\epsilon_{\text{mach}}\|A\|_2\|x\|)$ while $\min_i|\lambda_i(C^{-1}+G)|$ shrinks with $\sigma^2$ and $r$), not by $|\mathcal{C}|$ or iteration count. The next question is whether symmetric scaling ($I + |C|^{1/2} G |C|^{1/2}$ / Ostrowski relative perturbation) or low-rank/diagonal preconditioning restores deterministic certification on `L2`.
