# P15/L10 — Exact Branch-and-Bound Strict Oracle with Loewner Subtree Bound (#2618)

## Question and rounded-instance caveat
- **Question:** Can depth-first branch-and-bound over count vectors `c_1, ..., c_m` (`m = 6`), pruning with the exact integer Loewner subtree bound `S_up = S_fix + n' * sum_{j > d} v_j v_j^T`, answer the exact §354(c) staircase strict queries with identical decisions while visiting far fewer nodes than full enumeration `C(n + 5, 5)`, and does pruning improve as `n` grows?
- **Rounded-instance caveat (as #2605):** All instances use `L = 100` integer-rounded design rows `V = round(100 * F)` (`q = 2`, D- and A-optimality, `p = 3`). Transfer to unrounded real rows is separate ([Math] #2606).
- **Reuse:** Imports `load_mod`, `det_tradj`, `enum_exact`, `cmp_ratio`, and `exact_staircase` from `reports/p15-l10-exact-coverage/probe.py` via `importlib` (no copy; `mat_det_tradj` is a 5-line matrix-tuple generalisation of `det_tradj` for O(1) incremental `S_up` updates).

## Method and Loewner subtree bound
- At depth `d` with fixed `S_fix = sum_{i < d} c_i v_i v_i^T` and remaining budget `n'`, `S_up = S_fix + n' * sum_{j >= d} v_j v_j^T` satisfies `S <= S_up` in the Loewner order for every completion, hence `D <= D_up` and `(D/H)^p <= (D_up/H_up)^p` for every nonsingular completion.
- A node is pruned iff `D_up <= 0` or `A_up <= T * A_{a_i}` or `B_up <= T * B_{b_{i+1}}`, using exact integer/Fraction arithmetic at `delta in {0, C(R)}`, exact integer powers at `0.01 * L_x`, and `#2605`'s certified interval comparisons at `C(R) * (1 +/- 1e-6)` (never pruning on `UNKNOWN`).
- Every node evaluation (internal or leaf) increments `nodes`; `rho = (sum of nodes over all K + 1 queries) / C(n + 5, 5)`, and `rho/(K+1)` compares against per-query enumeration `(K + 1) * C(n + 5, 5)`.
- **Run metadata:** `probe.py` git SHA `9e00527f00eeddfc5135da6222f48f25f3147c84`, host `Windows-11-10.0.26300-SP0` (`AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`), Python `3.14.6`, PyTorch `2.15.0+cpu`, mpmath `1.3.0`, wall `207.4061 s`, summed CPU `376.5938 s`, seeds `7100..7149 (T1), 7100..7109 (T2)`, `7200..7249 (T1), 7200..7209 (T2)`.

## Tier 1 — 77 rounded fronts (274 pairs from #2605)

| Group | Pairs | Med rho | Max rho | Med rho/(K+1) | Med nodes | Max nodes | Med K+1 | Med |Z_n| | C(n+5,5) | Mismatches | UNKNOWN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F2_n4 | 36 | 2.595 | 6.071 | 0.782 | 327.0 | 765 | 3.0 | 75.0 | 126 | 0 | 0 |
| F2_n6 | 88 | 1.995 | 6.006 | 0.514 | 921.5 | 2775 | 4.0 | 381.0 | 462 | 0 | 0 |
| F4_n5 | 75 | 2.480 | 4.369 | 0.744 | 625.0 | 1101 | 3.0 | 186.0 | 252 | 0 | 0 |
| F4_n7 | 75 | 2.321 | 4.841 | 0.545 | 1838.0 | 3834 | 4.0 | 696.0 | 792 | 0 | 0 |
| **Combined** | **274** | **2.260** | **6.071** | **0.642** | **877.5** | **3834** | **4.0** | **381.0** | — | **0** | **0** |

## Tier 2 — scaling (F2 and F4 idx 0..9, n in {10, 14, 20}, delta in {0, C(R)})

| Family / n | Pairs | C(n+5,5) | Med |Z_n| | Med K+1 | Med rho | Max rho | Med rho/(K+1) | Med nodes | Max nodes | Wall (s) | Mismatches | UNKNOWN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F2_n10 | 20 | 3003 | 2862.0 | 4.5 | 1.333 | 3.827 | 0.325 | 4002.0 | 11491 | 0.5352 | 0 | 0 |
| F2_n14 | 20 | 11628 | 11427.0 | 4.5 | 1.016 | 3.986 | 0.269 | 11818.0 | 46350 | 1.7966 | 0 | 0 |
| F2_n20 | 20 | 53130 | 52839.0 | 6.5 | 1.095 | 5.092 | 0.198 | 58164.0 | 270527 | 43.2695 | 0 | 0 |
| F4_n10 | 20 | 3003 | 2862.0 | 3.5 | 1.421 | 3.490 | 0.451 | 4267.5 | 10479 | 0.6353 | 0 | 0 |
| F4_n14 | 20 | 11628 | 11427.0 | 5.0 | 1.564 | 5.317 | 0.364 | 18187.5 | 61821 | 2.9248 | 0 | 0 |
| F4_n20 | 20 | 53130 | 52839.0 | 5.5 | 1.512 | 5.336 | 0.289 | 80349.0 | 283499 | 13.6549 | 0 | 0 |

### Tier 2 breakdown by delta (`0` vs `C(R)`)

| Family / n / delta | Pairs | Med rho | Max rho | Med rho/(K+1) | Med nodes | Wall (s) |
|---|---:|---:|---:|---:|---:|---:|
| F2 n=10 delta=0 | 10 | 1.333 | 2.948 | 0.325 | 4002.0 | 0.2576 |
| F2 n=10 delta=C | 10 | 1.333 | 3.827 | 0.342 | 4002.0 | 0.2776 |
| F2 n=14 delta=0 | 10 | 0.984 | 3.241 | 0.269 | 11446.0 | 0.8229 |
| F2 n=14 delta=C | 10 | 1.067 | 3.986 | 0.277 | 12408.5 | 0.9738 |
| F2 n=20 delta=0 | 10 | 1.095 | 3.590 | 0.198 | 58164.0 | 20.7368 |
| F2 n=20 delta=C | 10 | 1.195 | 5.092 | 0.216 | 63514.0 | 22.5327 |
| F4 n=10 delta=0 | 10 | 1.401 | 3.409 | 0.441 | 4206.5 | 0.3106 |
| F4 n=10 delta=C | 10 | 1.421 | 3.490 | 0.451 | 4267.5 | 0.3247 |
| F4 n=14 delta=0 | 10 | 1.347 | 5.152 | 0.364 | 15661.5 | 1.4008 |
| F4 n=14 delta=C | 10 | 1.622 | 5.317 | 0.366 | 18859.0 | 1.5240 |
| F4 n=20 delta=0 | 10 | 1.459 | 5.225 | 0.289 | 77494.5 | 6.5817 |
| F4 n=20 delta=C | 10 | 1.609 | 5.336 | 0.293 | 85494.0 | 7.0732 |

## Oracles (O1–O3)
- **O1 (`PASS`):** B&B decisions match `#2605` exact `E` on all `274/274` Tier-1 pairs and brute force on all `120/120` Tier-2 pairs (`0` mismatches, `0` `UNKNOWN` at `delta in {0, C(R)}` and overall). Every `EXISTS` witness was re-evaluated directly via `det_tradj` and verified to strictly violate its staircase step.
- **O2 (`PASS` — pruning soundness):** Exhaustively enumerated every completion of every pruned subtree on the first 5 Tier-1 instances (`5512` subtrees) and the first 2 Tier-2 instances at `n = 20` (`188493` subtrees; `194005` total): `0` false prunes.
- **O3 (`PASS` — per-query agreement):** Across all `1062` Tier-1 staircase queries, B&B `EXISTS`/`NONE` answers match enumerated `exact_staircase` query answers with `0` mismatches.

## PROVED / OBSERVED
- **PROVED:** Exact Loewner dominance `S <= S_up` gives a sound exact-arithmetic pruning rule for both `det S` and `(det S / tr adj S)^p` (confirmed empirically by O2 across `194005` pruned subtrees with `0` false prunes).
- **OBSERVED:**
  - The Loewner bound is **too weak** to beat single-pass enumeration: Tier-1 combined median `rho = 2.260` (max `6.071`), median `rho/(K+1) = 0.642`.
  - On Tier 2, median `rho` stays above `1.0` everywhere and does **not** decrease strictly with `n`: `F2` `1.333` (`n=10`) -> `1.016` (`n=14`) -> `1.095` (`n=20`); `F4` `1.421` (`n=10`) -> `1.564` (`n=14`) -> `1.512` (`n=20`).
  - Reason: `S_up` allocates the full remaining budget `n'` to **every** unassigned candidate simultaneously, inflating the upper matrix by up to `m - d` times the actual budget until near the leaves (especially on `delta = C(R)`, where all `K + 1` queries return `NONE` and must certify the entire tree).

## Decision and next question
- **Decision:** **`BB-NO-GO`** — O1–O3 PASS, but median `rho` at `n = 20` is `1.095` (`F2`) and `1.512` (`F4`) (`> 0.10`), and neither family decreases strictly across `n = 10 -> 14 -> 20`.
- **Next question unlocked:** Test the supporting-hyperplane / tangent subtree bounds from `[Math] #2620` (exact for any rational `W > 0`, linear in `c` so the budget `sum c_j = n'` is respected rather than multiplied by `m - d`) in this same harness.
