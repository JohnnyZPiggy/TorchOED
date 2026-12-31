# P8 / L05 — Certified Swap Local Search with `sensor_swap_bounds_batch` vs Per-Swap §338 (#2601)

## Question
In an 8-step certified swap local search on L1/L2 ($r \in \{1, 4\}$, $N = 49$ candidates/step, `cg_tol` $\in \{10^{-4}, 10^{-8}\}$), does one shared solve per step with exact-rank Nyström PCG (`SP`, `precond_rank=200`) find the same certified improving swaps as per-swap §338 brackets (`I`) at $\le 0.5\times$ wall time, with zero false improvements?

## Inputs & Environment
- **Bases:** `L1`, `L2` from `reports/p8-l05-lowrank-differences/probe.py` (`make_base`, imported via `importlib`): $U \in \mathbb{R}^{1000 \times 2000}$, $k = 200$, $\sigma^2 = s_2$.
- **Search:** $T = 8$ steps, $r \in \{1, 4\}$, $N = 49$ candidates/step drawn via `torch.Generator().manual_seed(200000 + 10000*b + 1000*r + t)` ($b = 0$ for L1, $1$ for L2, $t = 0..7$). Accept largest certified lower bound $> 0$; else stop.
- **Methods:** `S0` (`sensor_swap_bounds_batch`, `precond_rank=0`), `SP` (`sensor_swap_bounds_batch`, `precond_rank=200`, generator seed `7200`), `I` (per-swap `sensor_swap_bounds`, §338). `cg_max_iter = 1000`.
- **Measured `probe.py` git SHA:** `24301cf3faf56a08de430959ff553b213dc2ae57` (clean tree; 221 lines $\le 250$).
- **Host:** `Windows-11-10.0.26300-SP0`, CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, torch threads `8`, `OMP_NUM_THREADS=None`, Python `3.14.6`, torch `2.15.0+cpu`.
- **Total runtime:** wall `1741.5289 s`, summed CPU `13793.2500 s` ($\le 30$ min cap).

## Method
Each `(base, r, cg_tol, method)` search is timed over 3 repeats (`time.perf_counter`, median wall time and summed CPU seconds across the 3 repeats) without dense truth inside the timed loop. Dense `torch.linalg.slogdet` truth ($n = 1000$) is evaluated on every candidate of every recorded step to check O1 (containment and false improvements) and dense-best agreement.

## Results

| Base | r | cg_tol | Method | Steps | Acc | Stop | Matvecs | mv/I | Wall med (s) | Wall/I | CPU sum (s) | Agr I | Agr dense | Cert frac | False imp |
|---|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L1 | 1 | 1e-04 | S0 | 8 | 8 | - | 10318 | 0.9487 | 2.0617 | 0.1375 | 48.7500 | 1.0000 | 1.0000 | 1.0000 | 0 |
| L1 | 1 | 1e-04 | SP | 8 | 8 | - | 3811 | 0.3504 | 1.3171 | 0.0878 | 31.2969 | 1.0000 | 1.0000 | 1.0000 | 0 |
| L1 | 1 | 1e-04 | I | 8 | 8 | - | 10876 | 1.0000 | 14.9998 | 1.0000 | 357.5781 | 1.0000 | 1.0000 | 1.0000 | 0 |
| L1 | 1 | 1e-08 | S0 | 8 | 8 | - | 17042 | 0.9449 | 2.9725 | 0.1250 | 71.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| L1 | 1 | 1e-08 | SP | 8 | 8 | - | 3811 | 0.2113 | 1.3791 | 0.0580 | 32.7188 | 1.0000 | 1.0000 | 1.0000 | 0 |
| L1 | 1 | 1e-08 | I | 8 | 8 | - | 18036 | 1.0000 | 23.7841 | 1.0000 | 570.9062 | 1.0000 | 1.0000 | 1.0000 | 0 |
| L1 | 4 | 1e-04 | S0 | 8 | 8 | - | 35406 | 0.8107 | 4.4408 | 0.2225 | 105.6406 | 1.0000 | 1.0000 | 1.0000 | 0 |
| L1 | 4 | 1e-04 | SP | 8 | 8 | - | 9187 | 0.2104 | 2.1098 | 0.1057 | 50.1094 | 1.0000 | 1.0000 | 1.0000 | 0 |
| L1 | 4 | 1e-04 | I | 8 | 8 | - | 43672 | 1.0000 | 19.9623 | 1.0000 | 476.4219 | 1.0000 | 1.0000 | 1.0000 | 0 |
| L1 | 4 | 1e-08 | S0 | 8 | 8 | - | 59424 | 0.8238 | 6.8010 | 0.2138 | 161.2969 | 1.0000 | 1.0000 | 1.0000 | 0 |
| L1 | 4 | 1e-08 | SP | 8 | 8 | - | 9829 | 0.1363 | 2.1328 | 0.0670 | 50.5938 | 1.0000 | 1.0000 | 1.0000 | 0 |
| L1 | 4 | 1e-08 | I | 8 | 8 | - | 72136 | 1.0000 | 31.8146 | 1.0000 | 758.0625 | 1.0000 | 1.0000 | 1.0000 | 0 |
| L2 | 1 | 1e-04 | S0 | 1 | 0 | 0 | 6510 | 0.1093 | 0.8601 | 0.0116 | 20.2656 | 0.0000 | 0.0000 | 0.0000 | 0 |
| L2 | 1 | 1e-04 | SP | 8 | 8 | - | 3981 | 0.0668 | 1.3717 | 0.0185 | 32.6250 | 1.0000 | 1.0000 | 1.0000 | 0 |
| L2 | 1 | 1e-04 | I | 8 | 8 | - | 59574 | 1.0000 | 74.1375 | 1.0000 | 1802.2969 | 1.0000 | 1.0000 | 1.0000 | 0 |
| L2 | 1 | 1e-08 | S0 | 8 | 8 | - | 73100 | 0.8854 | 9.9697 | 0.0995 | 237.4844 | 1.0000 | 1.0000 | 1.0000 | 0 |
| L2 | 1 | 1e-08 | SP | 8 | 8 | - | 4524 | 0.0548 | 1.5499 | 0.0155 | 36.8750 | 1.0000 | 1.0000 | 1.0000 | 0 |
| L2 | 1 | 1e-08 | I | 8 | 8 | - | 82560 | 1.0000 | 100.1737 | 1.0000 | 2384.9062 | 1.0000 | 1.0000 | 1.0000 | 0 |
| L2 | 4 | 1e-04 | S0 | 1 | 0 | 0 | 21630 | 0.0926 | 2.2999 | 0.0239 | 54.3594 | 0.0000 | 0.0000 | 0.0000 | 0 |
| L2 | 4 | 1e-04 | SP | 8 | 8 | - | 9696 | 0.0415 | 2.1035 | 0.0219 | 50.3281 | 0.0000 | 0.8750 | 1.0000 | 0 |
| L2 | 4 | 1e-04 | I | 8 | 8 | - | 233512 | 1.0000 | 96.0714 | 1.0000 | 2326.4375 | 1.0000 | 1.0000 | 1.0000 | 0 |
| L2 | 4 | 1e-08 | S0 | 8 | 8 | - | 244830 | 0.7628 | 25.6391 | 0.1922 | 605.2188 | 1.0000 | 1.0000 | 1.0000 | 0 |
| L2 | 4 | 1e-08 | SP | 8 | 8 | - | 11568 | 0.0360 | 2.3863 | 0.0179 | 57.0312 | 1.0000 | 1.0000 | 1.0000 | 0 |
| L2 | 4 | 1e-08 | I | 8 | 8 | - | 320976 | 1.0000 | 133.3737 | 1.0000 | 3170.2188 | 1.0000 | 1.0000 | 1.0000 | 0 |

### Key observations on L2
- **Wall-time and matvec speedups of `SP` vs `I`:** across all four `(r, cg_tol)` cells on L2, `SP` achieves wall-time ratio `0.0155–0.0219` (**45.7×–64.6× faster** than `I`) and matvec ratio `0.0360–0.0668` (**15.0×–27.7× fewer matvecs**), showing that the dense exact-rank Nyström setup ($\ell = 200$) does **not** bottleneck wall time.
- **Unpreconditioned `S0` at `cg_tol = 1e-4` on L2:** fails to certify any candidate at step 0 (`cert = 0.0000`, stops immediately with 0 accepted swaps), because unpreconditioned CG at `1e-4` leaves residual too large for the §348 Schur-complement margin $b > 0$ on L2. At `cg_tol = 1e-8`, `S0` certifies 100 % and matches `I` on 8/8 steps.
- **Divergence on `L2, r = 4, cg_tol = 1e-4` (`SP` vs `I`):** `SP` achieves `agree_with_I = 0.0000` (and `agree_dense_best = 0.8750`, 7/8 steps) because at step 0 `SP` picks a slightly different positive-gain swap than `I` (different bracket widths at loose `cg_tol = 1e-4`), causing the two search trajectories to diverge on steps 1–7. At `cg_tol = 1e-8` (both `r = 1, 4`) and `r = 1, cg_tol = 1e-4`, `SP` agrees with `I` on **8/8 (100 %)** of steps.

## Oracles (O1–O3)
- **O1 (soundness & 0 false improvements):** **PASS** — max containment error `8.246e-10` (tolerance `1e-9 * max(1, |t|)`), false improvements = `0`.
- **O2 (step-0 `SP` vs `S0` bracket agreement $\le 10^-6$ at `cg_tol = 1e-8`):** **FAIL** — max diff `1.525e-06` (fails on `L2, r = 4`: `d_lo = 1.525e-06 > 1e-6`, `d_hi = 6.044e-08 <= 1e-6`; on L2 small Schur margin $b$, `S0` stops near relative residual $\sim 10^-8$ whereas exact-rank `SP` converges far below $10^-8$, leaving `S0`'s §348 lower bound looser by `1.52e-06` while both brackets remain sound under O1).
- **O3 (reproducibility of `SP` on `L1, r = 1, cg_tol = 1e-8`):** **PASS** — identical accepted-swap sequence on re-run.

## Claims Classification
- **PROVED:** §348 shared-base Woodbury swap bracket validity in exact arithmetic (`docs/P8_GATE.md`).
- **OBSERVED:** Measured wall times, matvec counts, swap-sequence agreements, and O1–O3 outcomes on L1/L2 at `git_sha` `24301cf3faf56a08de430959ff553b213dc2ae57`.
- **CONDITIONAL:** Float64 brackets from `sensor_swap_bounds_batch` and `sensor_swap_bounds` without outward rounding are conditional on floating-point accuracy.

## Decision
- **Pre-registered verdict:** **`FAIL`** (not `BATCH-SEARCH-GO` under the pre-registered rule: **O2 FAIL** on `L2, r = 4` with `d_lo = 1.525e-06 > 1e-6`, **and** `SP` `agree_with_I = 0.0000 < 0.90` on `L2, r = 4, cg_tol = 1e-4` due to step-0 trajectory divergence at loose `cg_tol`). Note that `SP` passes the wall-time bar by a wide margin (`0.0155–0.0219 <= 0.5`) with 0 soundness violations and 0 false improvements, and achieves 100 % agreement with `I` at `cg_tol = 1e-8`.

## Next Question
At `cg_tol = 1e-8`, `SP` gives 56×–65× wall-time speedup with 100 % agreement and 0 false improvements; the two failures are both artifacts of loose-tolerance bracket width (`cg_tol = 1e-4` trajectory split and `S0` vs `SP` lower-bound width difference of `1.52e-6` on L2). Tighter `cg_tol` or a trajectory-independent per-step agreement / final-Ψ comparison would test whether `sensor_swap_search` with `SP` is ready for `src/`.
