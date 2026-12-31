# P13 / L08 — Common-Prior Mixed-Design Regret on Frozen K = 3 Instances (§353, #2600 + A1)

## Question
Gate **§353** ([Math] #2571) proves that common-prior mixed-design regret $G(\xi)$ can be strictly below both the best pure design $G_{\text{pure}} = \min_d G(e_d)$ and the pairwise surrogate $H^*$ (witness: $G^* = 1/18$ vs $1/12$). **Is the mixing gain material on the frozen $K = 3$ two-design instances of #2522 / #2559, or a corner-case artefact?** How large are $(G_{\text{pure}} - G^*)/G_{\text{pure}}$ and (for 3 designs) $(H^* - G^*)/H^*$ across the TV radius $\varepsilon$, and how accurately does the §353(c) no-mixing criterion predict $g \le 10^{-9}$?

## Inputs & Environment
- **Frozen 2-design set:** 150 $K = 3$ instances from `reports/p13-l08-multistate-rankings/probe.py` (`rand_instance`, seeds `34400..34549`, imported via `importlib` as-is: zero-diagonal loss matrix with independent integer off-diagonal entries in $1..9$; 0–1 loss is used only in the §353(d) O1 witness), two designs $D = \{d_1, d_2\}$, comparators $= D$.
- **3-design extension (supplementary):** 50 $K = 3$ instances (seeds `36000..36049`) generated with `rand_instance` plus a third design via `rand_lik` with the same label-count and cost rules; comparators $= \{d_1, d_2, d_3\}$. All 550 ordered $3 \times 3$ matrices $W(d, e)$ are recorded in `results.json` (`extension_3design.W_matrices`).
- **TV radii:** $\varepsilon \in \{j/10 : j = 0, \dots, 10\}$ (11 radii; 1,650 frozen 2-design pairs and 550 3-design pairs).
- **Measured code commit (`git_sha`):** `ebecbe082260dc1cbf08f06beb29dc1266bdae14` (clean tree; `probe.py` = 242 lines $\le 250$).
- **Host:** `Windows-11-10.0.26300-SP0`, CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD` (AMD Ryzen 7 4800H), Python `3.14.6`, torch `2.15.0+cpu`, SciPy `1.18.1`, `OMP_NUM_THREADS=1`.
- **Runtime:** wall `343.7922 s`, summed CPU `341.7188 s` ($\le 30$ min cap).

## Math (§353)
- **Oracle (§353(a)):** $G(\xi) = \max_{e, j} \max_{\pi, t, u} \big(\sum_d \xi_d (t_d + c_d) - a_{ej}^\top \pi - c_e\big)$ over nondominated rules $j$ of comparator $e$, subject to $t_d \le a_{di}^\top \pi$, $u \ge \pm(\pi - \pi_0)$, $\sum u \le 2\varepsilon$, $\pi \in \Delta_K$.
- **Cutting plane (§353(b)):** restricted master $L_S = \min \{v : \xi \in \Delta_D, \sum_d \xi_d r_d(w) \le v\ \forall w \in S\} \le G^* \le U = \min_t G(\xi_t)$.
- **No-mixing criterion (§353(c)):** $\min_\xi G(\xi) = G(e_{d^*})$ iff a convex combination $\lambda$ of active witnesses ($r_{d^*}(w) \ge G(e_{d^*}) - 10^{-10}$) satisfies $\sum_w \lambda_w r_d(w) \ge G(e_{d^*})$ for all $d$.
- **Two-design closed-form identity (A1 O4):** For $D = 2$ with $a = W(1, 2)$, $b = W(2, 1)$ and $\xi = (x, 1-x)$, $G(x) = H(x) = \max(xa, (1-x)b)$ identically (**identity, not a finding**). Thus $H^* - G^* = 0$ identically; if $a, b > 0$ then $G^* = H^* = ab/(a+b)$, $G_{\text{pure}} = \min(a, b)$, and $g = \min(a, b)/(a+b) \le 1/2$ ($g \ge 0.05 \iff \min/\max \ge 1/19$); if $a \le 0$ or $b \le 0$ then $G^* = H^* = G_{\text{pure}} = 0$.

## Method
For each instance, rule risk vectors from `rule_vectors(L, P)` are pruned to nondominated vectors. For each $(\text{instance}, \varepsilon)$, `probe.py` computes all ordered $W(d, e)$ and $G(e_d)$ via the §353(a) HiGHS LP oracle at $\xi = e_d$, solves the $D \times D$ $W$-matrix LP for $H^*$, evaluates the §353(c) no-mixing LP over the active oracle witnesses of $d^* = \arg\min_d G(e_d)$, and runs the §353(b) cutting-plane loop from $S = \emptyset$, $\xi_0 = (1/D, \dots, 1/D)$ to $U - L \le 10^{-10}$ (cap 50 iterations).

## Results

### Frozen 2-design set (150 instances × 11 radii = 1,650 pairs)
- **Distinct seeds with $\ge 1$ material radius ($g \ge 0.05$):** **85 / 150** (radii within a seed are not independent trials).
- **Eligible vs all-pairs material fractions:** **681/913 = 74.59 %** of eligible pairs ($G_{\text{pure}} > 10^{-9}$); **681/1650 = 41.27 %** of all 1,650 pairs.
- **Reconciliation against A1 exact-lift counts:** expected `913` eligible, `681` material (`74.59 %` eligible / `41.27 %` all), per-radius `(0,0), (40,31), (79,58), (90,64), (99,73), (100,75), (101,76) ×5`, `85/150` material seeds. **Measured: exact match on every count (0 discrepancies).**
- **Surrogate gap:** $H^* - G^* = 0$ on the 2-design set is an **algebraic identity** (not an empirical finding).

| ε | pairs | eligible (G_pure>1e-9) | material (g≥0.05) | frac (elig.) | frac (all) | median g | max g | H*−G* (identity = 0) | frac no-mix | §353(c) agree | iters (med/max) | cap |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 150 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.00e+00 | 1.0000 | 1.0000 (0) | 2.0 / 2 | 0 |
| 0.1 | 150 | 40 | 31 | 0.7750 | 0.2067 | 0.1393 | 0.4836 | -9.86e-16 | 0.7333 | 1.0000 (0) | 2.0 / 3 | 0 |
| 0.2 | 150 | 79 | 58 | 0.7342 | 0.3867 | 0.1252 | 0.4928 | -2.12e-15 | 0.4733 | 1.0000 (0) | 3.0 / 3 | 0 |
| 0.3 | 150 | 90 | 64 | 0.7111 | 0.4267 | 0.1357 | 0.4923 | -9.38e-16 | 0.4000 | 1.0000 (0) | 3.0 / 3 | 0 |
| 0.4 | 150 | 99 | 73 | 0.7374 | 0.4867 | 0.1366 | 0.4912 | -7.05e-16 | 0.3400 | 1.0000 (0) | 3.0 / 3 | 0 |
| 0.5 | 150 | 100 | 75 | 0.7500 | 0.5000 | 0.1448 | 0.4989 | -8.67e-16 | 0.3333 | 1.0000 (0) | 3.0 / 3 | 0 |
| 0.6 | 150 | 101 | 76 | 0.7525 | 0.5067 | 0.1530 | 0.4951 | -7.17e-16 | 0.3267 | 1.0000 (0) | 3.0 / 3 | 0 |
| 0.7 | 150 | 101 | 76 | 0.7525 | 0.5067 | 0.1530 | 0.4956 | -7.24e-16 | 0.3267 | 1.0000 (0) | 3.0 / 3 | 0 |
| 0.8 | 150 | 101 | 76 | 0.7525 | 0.5067 | 0.1530 | 0.4956 | -5.19e-16 | 0.3267 | 1.0000 (0) | 3.0 / 3 | 0 |
| 0.9 | 150 | 101 | 76 | 0.7525 | 0.5067 | 0.1530 | 0.4956 | -4.89e-16 | 0.3267 | 1.0000 (0) | 3.0 / 3 | 0 |
| 1.0 | 150 | 101 | 76 | 0.7525 | 0.5067 | 0.1530 | 0.4956 | -4.89e-16 | 0.3267 | 1.0000 (0) | 3.0 / 3 | 0 |
| **Overall** | **1650** | **913** | **681** | **0.7459** | **0.4127** | **0.1462** | **0.4989** | **-7.81e-16** | **0.4467** | **1.0000 (0)** | **3.0 / 3** | **0** |

### 3-design extension (50 instances × 11 radii = 550 pairs, supplementary)
- **Distinct seeds with $\ge 1$ material radius ($g \ge 0.05$):** **41 / 50**.
- **Eligible vs all-pairs material fractions:** **346/395 = 87.59 %** of eligible pairs; **346/550 = 62.91 %** of all 550 pairs.
- **Surrogate gap $(H^* - G^*)/H^*$ (3-design only):** median `-3.84e-16`, max `0.1159`, strict $H^* - G^* > 10^{-9}$ on **27 / 550** pairs.

| ε | pairs | eligible (G_pure>1e-9) | material (g≥0.05) | frac (elig.) | frac (all) | median g | max g | med / max (H*−G*)/H* | frac no-mix | §353(c) agree | iters (med/max) | cap |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 50 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.00e+00 / 0.0000 | 1.0000 | 1.0000 (0) | 2.0 / 2 | 0 |
| 0.1 | 50 | 21 | 17 | 0.8095 | 0.3400 | 0.1526 | 0.4740 | -3.91e-16 / 0.0864 | 0.5800 | 1.0000 (0) | 2.0 / 4 | 0 |
| 0.2 | 50 | 32 | 26 | 0.8125 | 0.5200 | 0.1748 | 0.4947 | -2.19e-16 / 0.0783 | 0.3600 | 1.0000 (0) | 3.0 / 5 | 0 |
| 0.3 | 50 | 42 | 38 | 0.9048 | 0.7600 | 0.1896 | 0.4792 | -4.76e-16 / 0.1101 | 0.1600 | 1.0000 (0) | 4.0 / 5 | 0 |
| 0.4 | 50 | 42 | 38 | 0.9048 | 0.7600 | 0.1691 | 0.4872 | -1.85e-16 / 0.1146 | 0.1600 | 1.0000 (0) | 4.0 / 5 | 0 |
| 0.5 | 50 | 43 | 37 | 0.8605 | 0.7400 | 0.2199 | 0.4997 | -4.27e-16 / 0.1159 | 0.1400 | 1.0000 (0) | 4.0 / 5 | 0 |
| 0.6 | 50 | 43 | 38 | 0.8837 | 0.7600 | 0.2083 | 0.4872 | -3.68e-16 / 0.1159 | 0.1400 | 1.0000 (0) | 4.0 / 5 | 0 |
| 0.7 | 50 | 43 | 38 | 0.8837 | 0.7600 | 0.2083 | 0.4872 | -4.27e-16 / 0.1159 | 0.1400 | 1.0000 (0) | 4.0 / 5 | 0 |
| 0.8 | 50 | 43 | 38 | 0.8837 | 0.7600 | 0.2083 | 0.4872 | -4.27e-16 / 0.1159 | 0.1400 | 1.0000 (0) | 4.0 / 5 | 0 |
| 0.9 | 50 | 43 | 38 | 0.8837 | 0.7600 | 0.2083 | 0.4872 | -4.27e-16 / 0.1159 | 0.1400 | 1.0000 (0) | 4.0 / 5 | 0 |
| 1.0 | 50 | 43 | 38 | 0.8837 | 0.7600 | 0.2083 | 0.4872 | -4.27e-16 / 0.1159 | 0.1400 | 1.0000 (0) | 4.0 / 5 | 0 |
| **Overall** | **550** | **395** | **346** | **0.8759** | **0.6291** | **0.2067** | **0.4997** | **-3.84e-16 / 0.1159** | **0.2818** | **1.0000 (0)** | **3.0 / 5** | **0** |

## Oracles (O1–O4)
- **O1 (§353(d) witness): PASS.** LP pipeline gives $G^* = 0.0555555555555556$ ($|G^* - 1/18| = 2.08e-17 \le 10^{-12}$), $H^* = 0.0833333333333333$ ($|H^* - 1/12| = 1.39e-17 \le 10^{-12}$), $\xi^* = (0.3333333333333333, 0.3333333333333333, 0.3333333333333333)$ ($\|\xi^* - (1/3,1/3,1/3)\|_\infty = 0.00e+00 \le 10^{-8}$), converged in 3 iterations; exact `fractions.Fraction` evaluation on the six cell vertices gives `1/18`.
- **O2 (1/400 simplex grid lower bound on first 20 frozen pairs): PASS.** All 20/20 pairs satisfy $-10^{-12} \le (\text{LP} - \text{grid}) \le 10^{-2} \max(1, \text{LP})$: $\min(\text{LP} - \text{grid}) = -7.63e-16$, $\max((\text{LP} - \text{grid})/\max(1, \text{LP})) = 4.44e-16$.
- **O3 (cutting-plane soundness & convergence): PASS.** 0 violations of $L \le U + 10^{-12}$ across all 2,200 pairs ($\max(L - U) = 6.87e-16$), 0 non-optimal HiGHS solves, 0 cap hits (all 2,200 pairs reached $U - L \le 10^{-10}$ in $\le 3$ iterations for 2-design and $\le 5$ iterations for 3-design).
- **O4 (two-design closed-form oracle, A1): PASS.** Cutting-plane $G^*$, $W$-LP $H^*$, and $G_{\text{pure}}$ match the closed-form formula from $(W(1,2), W(2,1))$ across all 1,650 frozen pairs with 0 violations of $|\Delta| \le 10^{-9} \max(1, |\text{value}|)$ and max deviation `1.13e-14`.

## Claims Classification
- **PROVED:** §353(a)–(c) oracle formulation, cutting-plane bounds $L_S \le G^* \le U$, active-witness no-mixing criterion (`docs/P13_GATE.md`), two-design identity $G(\xi) = H(\xi)$, and exact `Fraction(1, 18)` evaluation of the §353(d) witness on the six cell vertices.
- **OBSERVED:** On the 150 frozen $K = 3$ 2-design instances, 681/913 (74.59 % eligible; 41.27 % all pairs; 85/150 distinct seeds) have $g \ge 0.05$ (median $g = 0.1462$, max $g = 0.4989$), and §353(c) agrees with $g \le 10^{-9}$ on 1650/1650 (100.00 %) pairs. On the 50 3-design instances, 346/395 (87.59 % eligible; 62.91 % all pairs; 41/50 distinct seeds) have $g \ge 0.05$ (median $g = 0.2067$, max $g = 0.4997$), strict $H^* - G^* > 10^{-9}$ occurs on 27/550 pairs (max relative surrogate gap `0.1159`), with 550/550 (100.00 %) §353(c) agreement.
- **CONDITIONAL:** Float64 HiGHS LP optima and cutting-plane stopping without outward-rounded certified duals are conditional on floating-point solver accuracy (§353(a),(b)).

## Decision
- **Frozen 2-design set (pre-registered):** **`MIXING-MATTERS`** — fraction with $g \ge 0.05$ among $G_{\text{pure}} > 10^{-9}$ is **0.7459** ($\ge 0.10$), with O1–O4 **PASS**.
- **3-design extension (supplementary):** **`MIXING-MATTERS`** — fraction with $g \ge 0.05$ among eligible pairs is **0.8759** ($\ge 0.10$).

## Next Question
`MIXING-MATTERS` unlocks: (1) a `src/` `mixed_regret_design` implementation using the §353(b) cutting-plane loop with an exact rational re-check, and (2) the KL-ball version of common-prior mixed-design regret.
