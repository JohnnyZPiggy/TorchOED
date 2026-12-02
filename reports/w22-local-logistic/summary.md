# W22-Prep Published ICAOD Logistic Local-Design Reference (Issue #805)

- **Status:** PASS (finite-candidate Bernoulli logistic `log3` case; no timing/speed claim)
- **R workflow:** `.github/workflows/r-oracle.yml`, run `46883804286` (job `143469528833`), artifact `r-oracle-46883804286` (`r.json`, `runtime.json`, `sessionInfo.txt`)
- **Source / script SHA:** `94e8fe62aedb22ebd56a418c423eb7e948ef6c35` (frozen `refs.R` and `score.py` unchanged from #804)
- **R environment:** `R version 4.5.2 (2025-10-31)` on Ubuntu 24.04.5 LTS, `ICAOD 1.0.2` (recorded in `runtime.json` and `sessionInfo.txt`)
- **Python / Torch environment:** Python `3.14.6`, PyTorch `2.15.0+cpu`, 1 thread (`torch.set_num_threads(1)`, `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=1`), CPU `AMD Ryzen 7 4800H` (`AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`)
- **Frozen setup:** `x = (1, 2, 3)`, `beta = (-4, 1.3333)`, binomial Fisher information (`sqrt(p*(1-p)) * jacobian_features`), ICAOD `rseed = 1`, `iter = 40`

## Shared-Metric Comparison (`results.json` and `r.json`)

| Metric | Value | Source / Check |
| --- | --- | --- |
| R (`ICAOD::locally`) weights | `[0.500000403411971, 1.55675138714562e-11, 0.499999596572462]` | `r.json` (stochastic output preserved as-is) |
| R `negative_logdet` (`min_cost`) | `4.187341584501` | `r.json` (paper rounds to `4.187342`) |
| TorchOED (`approximate_design`) weights | `[0.5, 0.0, 0.5]` | `results.json` |
| TorchOED `logdet` (`weighted_information` + `d_optimality`) | `-4.187341584495736` | `results.json` |
| R weights rescored with TorchOED (`R_logdet`) | `-4.18734158450123` | `results.json` |
| Closed-form `[0.5, 0, 0.5]` `logdet` | `-4.187341584495736` | `results.json` (`|value - closed| = 0 <= 1e-10`) |
| D-efficiency vs R (`exp((value - R_logdet)/2)`) | `1.0000000000027467` | `results.json` (`>= 1 - 1e-8`, PASS) |
| Finite-candidate equivalence bound | `0.9999999999999991` | `results.json` (`>= 1 - 1e-9`, PASS) |
| R sign consistency (`|R_logdet + negative_logdet|`) | `2.3003821070233244e-13` | `results.json` (`<= 1e-10`, PASS) |

## Scope Boundaries

- The published paper's `0.4387143` ELB applies to the continuous interval `[0, 6]` and is not compared against the three-point finite-pool certificate above.
- This single finite-candidate published reference makes no continuous-optimum claim, no timing/speed claim, and does not by itself complete all nonlinear models or W22 acceptance.
- Directory contains exactly 7 files total: frozen inputs `refs.R`, `score.py` plus outputs `r.json`, `runtime.json`, `sessionInfo.txt`, `results.json`, `summary.md`.
