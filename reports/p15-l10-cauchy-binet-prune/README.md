# P15 / L10 Probe: Cauchy–Binet Allocation-Mass Determinant Prune vs Loewner (#2636)

## Question and Scope

In #2618 (`eab76dc9`), exact branch-and-bound with the Loewner subtree bound $S_{\mathrm{up}} = S_{\mathrm{fix}} + n' \sum_{j \text{ free}} v_j v_j^\top$ gave **BB-NO-GO** (median $\rho$ at $n = 20$ of 1.095 on F2 and 1.512 on F4), with the determinant (A) prune binding because $S_{\mathrm{up}}$ credits the full remaining budget $n'$ to every free candidate simultaneously.

**Question:** Does replacing the Loewner determinant bound $D_{\mathrm{up}}$ by the exact integer Cauchy–Binet allocation-mass bound $U_{\mathrm{CB}}$ in the A-condition prune bring the median $\rho$ at $n = 20$ to $\le 0.10$ for both F2 and F4 (or median per-pair $\rho_{\mathrm{CB}}/\rho_L \le 0.50$ for **CB-IMPROVES**), with identical exact decisions?

**Rounded-instance caveat (OBSERVED):** All instances use the #2605 / #2618 integer rounding $V = \operatorname{round}(100 F)$ ($L = 100$). Conclusions apply to this exact integer model only, not directly to unrounded real-valued design matrices (see [Math] #2606 / #2641).

## Bound and Proof Sketch (PROVED)

- **Cauchy–Binet identity:** For $V \in \mathbb{Z}^{6 \times 3}$ and counts $c \in \mathbb{Z}_{\ge 0}^6$,
  $$\det S(c) = \sum_{|I| = 3} (\det V_I)^2 \prod_{i \in I} c_i,$$
  summed over the $\binom{6}{3} = 20$ triples $I \subset \{0,\dots,5\}$, with every coefficient $(\det V_I)^2 \ge 0$.
- **Product balancing:** At an internal node with fixed counts $c_i$ ($i < d$) and $n'$ units left for free indices $i \ge d$, let $q_I = |I \cap \{d,\dots,5\}|$. By integer AM–GM (replacing any two factors differing by $\ge 2$ by $x+1, y-1$ strictly increases their product), the maximum of $\prod_{i \in I,\, i \ge d} c_i$ subject to $\sum_{i \ge d} c_i = n'$ is achieved at balanced integers and equals
  $$P_0(n') = 1, \qquad P_q(n') = a^{q-b}(a+1)^b \quad (q > 0,\; a = \lfloor n'/q \rfloor,\; b = n' \bmod q),$$
  which is $0$ whenever $q > n'$.
- **Bound:** Defining
  $$U_{\mathrm{CB}} = \sum_{|I|=3} (\det V_I)^2 \Big(\prod_{i \in I,\, i < d} c_i\Big) P_{q_I}(n'),$$
  we have $\det S(c) \le U_{\mathrm{CB}} \le \det S_{\mathrm{up}}$ for every completion $c$ (singular completions included), because every triple is bounded above term-by-term and $P_q(n') \le (n')^q$.

## Implementation Note

Variant L (`bb_query`), `prep_gram`, `staircase_steps`, `cmp_gt`, `enum_query_ans`, and the #2605 / #2526 / #2544 helpers are imported unchanged via `importlib` from `reports/p15-l10-exact-bb-oracle/probe.py`. Variant CB (`bb_query_cb`, 39 lines $\le 45$) is the single permitted copy of `bb_query`, modifying only the internal-node A-condition prune to use $U_{\mathrm{CB}}$ while keeping the Loewner B-condition prune, leaves, node-count definition, witness re-check, and `UNKNOWN` handling identical to #2618.

## Results (OBSERVED)

All numbers below are derived directly from `results.json`. Across all 137 instances (77 Tier-1 + 60 Tier-2), the number of nonzero $3 \times 3$ minors is `min = 20`, `max = 20` (out of 20).

| Group | Pairs | Med $\rho_L$ | Max $\rho_L$ | Med $\rho_{\mathrm{CB}}$ | Max $\rho_{\mathrm{CB}}$ | Med $\rho_{\mathrm{CB}}/\rho_L$ | A-extra / Pruned (CB) | Wall L (s) | Wall CB (s) | Wall Enum (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tier 1 (combined) | 274 | 2.2599 | 6.0714 | 1.5569 | 4.1688 | 0.6565 | 0.3138 (20213/64419) | 12.0752 | 17.0653 | 0.8715 |
| F2_n10 | 20 | 1.3327 | 3.8265 | 0.8195 | 1.8914 | 0.6170 | 0.1934 (4449/23003) | 0.5382 | 0.5797 | 0.7279 |
| F2_n14 | 20 | 1.0163 | 3.9861 | 0.6385 | 1.8906 | 0.6259 | 0.1584 (12311/77707) | 1.8053 | 1.9038 | 2.7381 |
| F2_n20 | 20 | 1.0947 | 5.0918 | 0.6505 | 2.5428 | 0.5774 | 0.1447 (57698/398797) | 10.3360 | 10.4668 | 12.4942 |
| F4_n10 | 20 | 1.4211 | 3.4895 | 0.8949 | 2.4665 | 0.6330 | 0.2181 (5791/26552) | 0.6294 | 0.6714 | 0.7256 |
| F4_n14 | 20 | 1.5641 | 5.3166 | 0.9404 | 2.9180 | 0.6116 | 0.2110 (24949/118241) | 2.9280 | 2.9452 | 2.7463 |
| F4_n20 | 20 | 1.5123 | 5.3359 | 0.8855 | 2.9998 | 0.5535 | 0.1914 (96079/502062) | 13.7027 | 12.6648 | 12.4654 |

*Note:* `Wall CB (s)` includes the exact integer precomputation of all 20 minors $(\det V_I)^2$ and the $P_q(n')$ table. `A-extra / Pruned (CB)` is the fraction of CB-pruned internal nodes pruned by the CB A-test (including $U_{\mathrm{CB}} = 0$) that the Loewner test would not prune.

## Oracles (OBSERVED)

- **O1 (decision & witness soundness):** **PASS** — all 274 Tier-1 CB decisions match #2605 `E`, all 120 Tier-2 CB decisions match brute force, every `EXISTS` witness re-evaluates to violate its step, and 0 `UNKNOWN` occur at $\delta \in \{0, C(R)\}$.
- **O2 (exhaustive internal-node bound soundness):** **PASS** — **230,626** internal nodes evaluated by CB across the first 5 Tier-1 instances and the first 2 Tier-2 $n = 20$ instances checked against exact completion maxima and $\det S_{\mathrm{up}}$; **0 violations**.
- **O3 (Tier-1 per-query agreement):** **PASS** — **1,062** Tier-1 CB query answers (`EXISTS`/`NONE`/`UNKNOWN`) match enumerated `exact_staircase` answers.
- **O4 (Variant L reproduction):** **PASS** — **394** pairs (274 Tier-1 + 120 Tier-2) reproduce #2618's exact Variant L node totals identically.

## Decision and Next Question

- **Decision:** **`CB-NO-GO`**
  - All four oracles O1–O4 PASS.
  - At $n = 20$, median $\rho_{\mathrm{CB}}$ is **0.6505** (F2) and **0.8855** (F4), well above the **CB-GO** bar (`<= 0.10`).
  - Median per-pair ratio $\rho_{\mathrm{CB}}/\rho_L$ at $n = 20$ is **0.5774** (F2) and **0.5535** (F4), missing the **CB-IMPROVES** bar (`<= 0.50`) on both families; CB wall time (10.47 s / 12.66 s) remains comparable to full enumeration (12.49 s / 12.47 s).
- **Next question unlocked:** Per the pre-registered stop rule, no near-identical balancing variants are pursued. Enumeration remains the exact oracle at these sizes; the track moves to rounded → real coverage transfer ([Math] #2606 / #2641) and tangent subtree bounds (#2651).

## Provenance

- **Measured `probe.py` git SHA:** `1b1d7fc6b298e95cdf2b4d5744f47dacd4d1cc42`
- **Host:** `Windows-11-10.0.26300-SP0` · CPU: `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`
- **Runtime:** Python `3.14.6` · PyTorch `2.15.0+cpu` · mpmath `1.3.0`
- **Timing:** wall `215.7883 s` · summed CPU `394.1875 s`
- **Seeds:** F2 `7100..7149 (T1), 7100..7109 (T2)`, F4 `7200..7249 (T1), 7200..7209 (T2)`, rounding `L = 100`
