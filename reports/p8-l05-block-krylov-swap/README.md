# P8/L05 — Two-Stage §358 Block-Krylov Swap Brackets vs Adaptive §337 Radau (#2628)

## Question and inputs
- **Question:** On the `#2527` swap pairs, does the a-posteriori §358 two-stage block-Krylov bracket (deletion on $A$, then addition on $C = A - W_D W_D^\top$) reach the `#2527` per-pair width target ($\varepsilon/8$, split as $\varepsilon/16$ per stage) in fewer column matvecs than adaptive §337 Gauss–Radau?
- **Gate commit:** Appended §358 byte-identically to `docs/P8_GATE.md` (block SHA-256 `28037f75bceba66bec53dc7ab1549644aa613e95c3ae2edc1396dc683fbb3c9a`, whole-file SHA-256 `5415f23a90947b61db06b2bd0199b5b382b633a94a5f01f6f57e04c1847695e9`).
- **Inputs:** Frozen bases `B1`, `B2`, `L1`, `L2` via `make_base` from `reports/p8-l05-lowrank-differences/probe.py` (`importlib`); 49 `r = 4` swaps (seeds `100000 + 10000*f + 1000*q + j (r=4, j=1..49)`) and 16 Rademacher probes (seed `33700`), `eps in {0.5, 0.1}`, 784 pairs per `(base, eps)` cell.
- **Method:** Block Arnoldi on $X \in \{A, C\}$ from $[z, W]$ ($s + 1 = 5$ columns) with DGKS reorthogonalisation and relative `1e-12` deflation; checkpoints $K \in \{1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64\}$ plus exact invariant-subspace breakdown; exact §358(a) projected integral $I_0 = \sigma z_V^\top[\log(T + \sigma W_V W_V^\top) - \log T]z_V$ with 64-node Gauss–Legendre quadrature on $t = (1 - x)/x$ for the error integrals (checked at stopping checkpoints with 128 nodes).
- **Baselines:** (i) `#2527` `matvecs_adaptive` read from `reports/p8-l05-radau-brackets/results.json` (recomputed identically on all 8 rows); (ii) amortised `#2527` $\sum K_Q + \sum_{\text{probes}} K_A$ recomputed via `importlib` from `reports/p8-l05-radau-brackets/probe.py`. Context from `#2581` (`af1a2934`): shared-base §348 Woodbury brackets used `29664` (`eps=0.5`) / `30900` (`eps=0.1`) matvecs on L2.
- **Run metadata:** `probe.py` git SHA `28d15c23a89c9c09173f24ae8feb0469aaf7f84c`, host `Windows-11-10.0.26300-SP0` (`AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`), Python `3.14.6`, PyTorch `2.15.0+cpu`, wall `366.0801 s`, summed CPU `2885.2188 s`.

## Per-(base, eps) results
| Base | eps | Stopped | mv_BK med | mv_BK max | mv_BK total | Base (i) `#2527` | Base (ii) amort. | Ratio (i) | Ratio (ii) | Share ap / res | med `b_del` | med `b_add` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| B1 | 0.5 | 784/784 | 20.0 | 20 | 15680 | 11024 | 5648 | 1.422x | 2.776x | 0.00 / 1.00 | 651.19 | 705.94 |
| B1 | 0.1 | 784/784 | 20.0 | 20 | 15680 | 11996 | 6057 | 1.307x | 2.589x | 0.00 / 1.00 | 651.19 | 705.94 |
| B2 | 0.5 | 784/784 | 20.0 | 20 | 15680 | 15233 | 7745 | 1.029x | 2.025x | 0.00 / 1.00 | 14116.83 | 10998.75 |
| B2 | 0.1 | 784/784 | 20.0 | 20 | 15680 | 15504 | 7872 | 1.011x | 1.992x | 0.00 / 1.00 | 14116.83 | 10998.75 |
| L1 | 0.5 | 784/784 | 120.0 | 120 | 94080 | 12301 | 6253 | 7.648x | 15.046x | 0.00 / 1.00 | 10.80 | 10.80 |
| L1 | 0.1 | 784/784 | 120.0 | 120 | 94080 | 13091 | 6659 | 7.187x | 14.128x | 0.00 / 1.00 | 10.80 | 10.80 |
| L2 | 0.5 | 784/784 | 420.0 | 420 | 329280 | 57068 | 29228 | 5.770x | 11.266x | 0.00 / 1.00 | 127640.24 | 130949.84 |
| L2 | 0.1 | 784/784 | 420.0 | 420 | 329280 | 61331 | 31427 | 5.369x | 10.478x | 0.00 / 1.00 | 127640.24 | 130949.84 |

## Oracles (O1–O3)
- **O1 (containment):** `FAIL` — `494` violations across 6,272 pair-eps checks (`O1_max_err = 5.700e-08`, tolerance `1e-9 * max(1, |truth|) + quad_disc`). Violations occur on `L2` at exact rank-200 invariant-subspace breakdown (`K = 42`, zero-width point interval `[I0, I0]`), where float64 eigendecomposition rounding of `T` at `cond(X) = 2.15e7` and `M = 1000` is `O(1e-8)`.
- **O2 (§358(f) exact checks):** `PASS` — both exact examples give `{log(5/4)}` at `K = 1` with `max_err = 4.996e-16` (`<= 1e-12`).
- **O3 (§358(b) pointwise):** `PASS` — `20` B1 pairs (both stages, `t in {0, 1, u_X}`) satisfy `|f_t - f0_t| <= e_t` with `O3_max_rel_excess = 9.794e-13` (`<= 1e-9`).
- **Quadrature discrepancy (64 vs 128 Gauss–Legendre nodes):** `max |Delta_64 - Delta_128| = 4.238e-11` (CONDITIONAL, float64).

## PROVED / OBSERVED / CONDITIONAL
- **PROVED:** Gate §358(a)–(d) (block-Krylov projection, pointwise error bound, two-stage bracket, and a-priori rate) committed in `docs/P8_GATE.md`.
- **OBSERVED:** Two-stage §358 block Krylov uses `11.266x` (`eps=0.5`) and `10.478x` (`eps=0.1`) more column matvecs than amortised §337 Radau on `L2` (`329280` vs `29228` / `31427`), `15.046x` / `14.128x` on `L1`, and `1.992x`–`2.776x` on `B1`/`B2`. Baseline (i) recomputation matches `#2527` `results.json` identically on all 8 rows.
- **CONDITIONAL:** Float64 quadrature (64/128-node Gauss–Legendre) and float64 eigendecomposition of `T` are not outward-rounded; on `L2` (`cond = 2.15e7`), exact-breakdown point intervals incur `O(1e-8)` rounding error (`O1_max_err = 5.700e-08`).

## Decision and diagnosis
- **Decision:** **`BK-NO-GO`** — on `L2`, total `mv_BK` is `11.266x` (`eps=0.5`) and `10.478x` (`eps=0.1`) of amortised §337 Radau (well above the `<= 0.5x` GO and `<= 1.0x` COMPETITIVE bars), and O1 fails on float64 point-interval rounding at `K = 42` on `L2`.
- **Binding branch and role of `b = ||W||_2^2`:** The residual branch of §358(b) governs stopping (`share_residual_median = 1.00`, `share_apriori_median = 0.00` on all 8 rows), because the Chebyshev a-priori rate decays too slowly. Before exact rank exhaustion (`K = 2` on rank-8 B1/B2, `K = 12` on rank-50 L1, `K = 42` on rank-200 L2), the residual bound `e_t = 2 g_t h_t d_y + g_t^2 h_t^2 d_B` is dominated by the large perturbation norm `b = ||W||_2^2` (median `127640.24` / `130949.84` on L2, `14116.83` / `10998.75` on B2, `651.19` / `705.94` on B1, `10.80` / `10.80` on L1) through `h_t = sqrt(Mb)/(l+t)` and the deletion factor `g_t = 1 + b/(l+t)`, so the bracket never closes to `eps/16` before exhausting the finite-rank range of `H`.
- **Next question unlocked:** Close the block-Krylov route for P8/L05 per-probe swap differences and keep §337 + §348/§357.
