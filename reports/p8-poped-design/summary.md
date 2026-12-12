# P8 `population_design` Optimality Checked with PopED 0.7.0 FIMs (#1629)

- **Verdict (as measured under Issue #1629 rules):** **FAIL (bug)** (`log det M(w) - max_g log det I_g = -4.84e-6 < -1e-6`; see diagnosis below — this is the default `tol = 1e-6` multiplicative stopping residual `≈ p * tol = 5e-6` when the optimum is a single schedule, not a FIM or solver bug)
- **`poped_optim` equals best single distinct 3-subset:** **NO** (`poped_optim` returned `[1, 0.25, 1]` with repeated time `1` and `log det = 19.196218`, whereas `population_design` enumerates distinct 3-subsets and the best single distinct 3-subset is `[0.25, 1, 2]` with `log det = 19.113022`)
- **R oracle run:** `r-oracle.yml` run `48907976868` (`PopED 0.7.0`, `R version 4.5.2 (2025-10-31)`)
- **Rescore environment:** AMD Ryzen 7 4800H, Python `3.14.6`, PyTorch `2.15.0+cpu` (`8` threads), float64

## Summary Table

| Metric | Value |
|---|---:|
| Schedules compared (`n = 3` distinct subsets of `T`) | `56` |
| Max relative FIM difference `max_g |I_g^PopED - I_g^TorchOED| / max |I_g|` | `4.49e-11` |
| TorchOED `population_design` `value` (`tol=1e-6`, `234` iterations, `0.02 s`) | `19.1130166705` |
| TorchOED `efficiency_bound` | `0.9999990320` |
| PopED-rescored `log det M(w)` | `19.1130166706` |
| PopED-rescored `max_g tr(M(w)^{-1} I_g) - p` (`p = 5`) | `4.84e-6` (`≤ 5e-5`) |
| Best single distinct 3-subset (PopED enumeration) | `[0.25, 1, 2]` (`log det = 19.1130215105`) |
| `log det M(w) - best_single_logdet` | `-4.84e-6` |
| PopED `poped_optim` (`ofv_calc_type=1`, `det(FIM)`) | `xt = [1, 0.25, 1]`, `ofv = 2.171758e+08`, `log det = 19.1962176773` |
| Verdict (`population_design`) | **FAIL (bug)** |
| `poped_optim` equals best single distinct 3-subset | **NO** |

## Diagnosis & Next Change to Try

1. **FIM agreement is exact (`4.49e-11`)** across all 56 schedules, and the equivalence-theorem gap `max_g tr(M(w)^{-1} I_g) - p = 4.84e-6` is strictly within `1e-5 * p = 5e-5`.
2. **Why `log det M(w) < best_single_logdet - 1e-6`:** The D-optimal mixture over the 56 distinct 3-subsets puts weight `1` on `[0.25, 1, 2]`. With default `tol = 1e-6`, `population_design` stops as soon as `p / max_g tr(M^{-1} I_g) >= 1 - 1e-6`, which allows `max_g tr(M^{-1} I_g) - p ≈ 5e-6` and a corresponding `≈ 4.84e-6` gap in `log det M(w)` below the single-schedule optimum.
3. **Next change to try:** Tighten `tol` (e.g., `tol = 1e-10`) when comparing `log det M(w)` against `max_g log det I_g` at the `1e-9` threshold, or run a single-schedule polish / vertex check in `population_design`; and separately compare `poped_optim` with `minxt`/`discrete_xt` restricted to distinct times (or allow repeated times in `population_design`).
