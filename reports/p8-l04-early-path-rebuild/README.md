# P8 / L04 — Early Frank–Wolfe Path Nyström Reuse & Certified β/α Rebuild Trigger on S3 (#2602)

## Question
Along the **early** S3 Frank–Wolfe path ($t \in \{1, 2, 5, 10, 20, 50, 100, 200, 500, 1000\}$), where the weights move significantly, (1) when does reusing a single Nyström preconditioner $P_0$ ($\ell = 80$, built at $t = 1$) stop paying, and (2) does a certified rebuild trigger based on $\beta / \alpha > 4$ (from $S = \bar{G}(w_{\text{ref}}) + \bar{G}(w_t)$) keep total column-matvecs within 10 % of $\min(\text{total}(F), \text{total}(R))$?

## Inputs & Environment
- **Instance:** S3 (`n = 200`, `m = 300`, `k = 10`, $\sigma = 10^{-2}$, seed `4042`, $K = U^\top U$), `build_nystrom` ($\ell = 80$, seed `7080`), `run_pcg_gap`, `kappa_precond`, and `dense_eval` imported via `importlib` from #2553, #2565, and #2590.
- **Iterates:** `sensor_placement(K, 10, sigma=1e-2, tol=1e-12, max_iter=t)` for $t \in \{1, 2, 5, 10, 20, 50, 100, 200, 500, 1000\}$ (max relative $\ell_1$ move from $w_1$: `0.1092`).
- **Measured `probe.py` git SHA:** `62696c7e13e4c8f61639c08532326a682440ce1c` (clean tree; 142 lines $\le 200$).
- **Host:** `Windows-11-10.0.26300-SP0`, CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, torch `2.15.0+cpu`.
- **Runtime:** wall `66.5890 s`, summed CPU `526.9688 s` ($\le 30$ min cap).

## Method
At each iterate $w_t$ and `cg_tol` $\in \{10^{-6}, 10^{-8}\}$ (`MAX_ITER = 1000`), we compare four column-matvec counts (including $\ell = 80$ setup matvecs per build and $m = 300$ residual matvecs per solve): **(0)** unpreconditioned CG, **(F)** fresh Nyström $P$ at every iterate, **(R)** $P_0$ built at $t = 1$ and never rebuilt, and **(T)** certified trigger rebuilding (and re-solving, counting both solves) iff $\alpha = 0$ or $\beta/\alpha > 4$.

## Results — Primary (`cg_tol = 1e-6`)

| t | status | rel ℓ₁ | exact gap | S | β/α | reb | mv(0) | mv(F) | mv(R) | mv(T) | R/F | κ(F) | κ(R) | κ(T) |
|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 |  | 0.0000 | 2.31e+01 | - | - | N | 203752 | 31027 | 31027 | 31027 | 1.0000 | 883.0 | 883.0 | 883.0 |
| 2 |  | 0.0029 | 2.22e+01 | 4.53e+01 | ∞ | Y | 203512 | 31006 | 31220 | 62226 | 1.0069 | 883.0 | 900.8 | 883.0 |
| 5 |  | 0.0095 | 2.06e+01 | 4.28e+01 | ∞ | Y | 203795 | 31038 | 31625 | 62600 | 1.0189 | 884.7 | 900.9 | 884.7 |
| 10 |  | 0.0184 | 1.82e+01 | 3.88e+01 | ∞ | Y | 203845 | 31026 | 31948 | 62606 | 1.0297 | 880.6 | 902.8 | 880.6 |
| 20 |  | 0.0334 | 1.58e+01 | 3.40e+01 | ∞ | Y | 203779 | 31131 | 32228 | 62982 | 1.0352 | 898.8 | 913.5 | 898.8 |
| 50 |  | 0.0655 | 1.07e+01 | 2.64e+01 | ∞ | Y | 205039 | 31011 | 32470 | 63082 | 1.0470 | 886.7 | 908.2 | 886.7 |
| 100 |  | 0.0967 | 5.50e+00 | 1.62e+01 | ∞ | Y | 205346 | 31071 | 32517 | 62806 | 1.0465 | 881.2 | 901.2 | 881.2 |
| 200 |  | 0.1092 | 4.36e-01 | 5.94e+00 | ∞ | Y | 205443 | 31054 | 32574 | 62422 | 1.0489 | 880.2 | 901.9 | 880.2 |
| 500 |  | 0.1092 | 3.48e-03 | 4.40e-01 | 39.85 | Y | 205697 | 31082 | 32540 | 62102 | 1.0469 | 879.7 | 901.8 | 879.7 |
| 1000 |  | 0.1092 | 4.08e-07 | 3.49e-03 | 1.19 | N | 205476 | 31045 | 32580 | 30988 | 1.0494 | 879.7 | 901.8 | 879.7 |

- **Totals (`1e-06`):** `(0) = 2045684`, `(F) = 310491`, `(R) = 320729`, `(T) = 562841`; `max(R/F) = 1.0494`, `total(T) / min(F, R) = 1.8127`.
- **Rebuilds (`1e-06`):** `8 / 9` post-$t=1$ iterates (`88.9 %`), at `t = [2, 5, 10, 20, 50, 100, 200, 500]`.

## Results — Supplementary (`cg_tol = 1e-8`)

| t | status | rel ℓ₁ | exact gap | S | β/α | reb | mv(0) | mv(F) | mv(R) | mv(T) | R/F | κ(F) | κ(R) | κ(T) |
|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 |  | 0.0000 | 2.31e+01 | - | - | N | 273849 | 40767 | 40767 | 40767 | 1.0000 | 883.0 | 883.0 | 883.0 |
| 2 |  | 0.0029 | 2.22e+01 | 4.53e+01 | ∞ | Y | 273542 | 40788 | 41014 | 81802 | 1.0055 | 883.0 | 900.8 | 883.0 |
| 5 |  | 0.0095 | 2.06e+01 | 4.28e+01 | ∞ | Y | 273346 | 40707 | 41566 | 82084 | 1.0211 | 884.7 | 900.9 | 884.7 |
| 10 |  | 0.0184 | 1.82e+01 | 3.88e+01 | ∞ | Y | 272832 | 40688 | 42063 | 82266 | 1.0338 | 880.6 | 902.8 | 880.6 |
| 20 |  | 0.0334 | 1.58e+01 | 3.40e+01 | ∞ | Y | 273622 | 40926 | 42529 | 82684 | 1.0392 | 898.8 | 913.5 | 898.8 |
| 50 |  | 0.0655 | 1.07e+01 | 2.64e+01 | ∞ | Y | 273416 | 40795 | 42741 | 82879 | 1.0477 | 886.7 | 908.2 | 886.7 |
| 100 |  | 0.0967 | 5.50e+00 | 1.62e+01 | ∞ | Y | 274053 | 40715 | 42911 | 82359 | 1.0539 | 881.2 | 901.2 | 881.2 |
| 200 |  | 0.1092 | 4.36e-01 | 5.94e+00 | ∞ | Y | 273526 | 40758 | 42915 | 81853 | 1.0529 | 880.2 | 901.9 | 880.2 |
| 500 |  | 0.1092 | 3.48e-03 | 4.40e-01 | 39.85 | Y | 273725 | 40782 | 42919 | 81476 | 1.0524 | 879.7 | 901.8 | 879.7 |
| 1000 |  | 0.1092 | 4.08e-07 | 3.48e-03 | 1.19 | N | 274176 | 40719 | 42928 | 40657 | 1.0542 | 879.7 | 901.8 | 879.7 |

- **Totals (`1e-08`):** `(0) = 2736087`, `(F) = 407645`, `(R) = 422353`, `(T) = 738827`; `max(R/F) = 1.0542`, `total(T) / min(F, R) = 1.8124`.
- **Rebuilds (`1e-08`):** `8 / 9` post-$t=1$ iterates (`88.9 %`), at `t = [2, 5, 10, 20, 50, 100, 200, 500]`.

## Oracles (O1–O3)
- **O1 (`(0)` max iterations == `sensor_gap_bound(..., precond_rank=0)["cg_iterations"]`):** **PASS** (exact match across all 10 iterates × 2 `cg_tol` values).
- **O2 (certified G_bar >= exact_gap - 1e-9*max(1, |gap|)):** **PASS** (0 violations across all methods and iterates).
- **O3 (non-rebuild certified drift kappa_T(w_t)/kappa_T(w_ref) <= (beta/alpha)*(1 + 1e-8)):** **PASS** (checked at $t = 1000$, the only non-rebuild post-$t=1$ iterate).

## Claims Classification
- **PROVED:** Spectral drift bound $\kappa_R(w_t)/\kappa_R(w_{\text{ref}}) \le \beta/\alpha$ from $S = \bar{G}(w_{\text{ref}}) + \bar{G}(w_t)$ (#2586 A1).
- **OBSERVED:** Along S3's early FW path (`rel_l1` up to `0.1092`), reusing $P_0$ from $t = 1$ keeps `R/F <= 1.0494` (`1e-6`) and `<= 1.0542` (`1e-8`), while `(T)` rebuilds at `8/9` (`88.9 %`) post-$t=1$ iterates because global gap $S$ is large early in FW (`total(T)/min(F,R) = 1.8127`).
- **CONDITIONAL:** Float64 PCG gap bounds without outward rounding are conditional on floating-point accuracy.

## Decision
- **Pre-registered verdict (`cg_tol = 1e-6`):** **`REUSE-SUFFICES`** — `max(R/F) = 1.0494 <= 1.25` at every iterate (and O1–O3 **PASS**), so static reuse of $P_0$ suffices on S3 without any rebuild trigger. (Secondary observation: the global-gap $\beta/\alpha$ trigger itself is vacuous early on, rebuilding at 8/9 post-$t=1$ iterates.)

## Next Question
`REUSE-SUFFICES` on S3 unlocks testing preconditioner reuse and a sharper per-coordinate drift trigger on a harder instance (e.g., S4 or strongly shifting sparse supports).
