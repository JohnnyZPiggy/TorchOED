# W22-prep local Michaelis–Menten D-design comparison (#796)

Verdict: **PASS** (development reference check on the frozen Gaussian Michaelis–Menten pipeline; not a W22 published-example acceptance claim or feature change).

## Provenance and environment

- **Source / adapter SHA:** `44ffd64d73f49a935590c9060d34675f8c372ebc` (`runtime.json`, `results.json`)
- **R workflow:** `.github/workflows/r-oracle.yml` run `46873744208` (`script=reports/w22-local-mm/refs.R`, `args=""`)
- **R runtime:** `R version 4.5.2 (2025-10-31)` on `x86_64-pc-linux-gnu` / `Ubuntu 24.04.5 LTS` (`sessionInfo.txt`); `OptimalDesign` `1.0.1`, `jsonlite` `2.0.0` (`runtime.json`)
- **CPU scorer host:** AMD Ryzen 7 4800H (`AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`), Python `3.14.6`, PyTorch `2.15.0+cpu`, `threads=1`, `seed=0` (`results.json`)

## Model and shared-metric results

- **Model:** Michaelis–Menten `V = 1, K = 1` on `x = (0, 1/3, 2/3, 1)`, D criterion (`inputs.csv`, `score.py`). Autograd `jacobian_features` matched frozen `dV, dK` within `rtol=1e-12, atol=1e-12`.
- **Weights:** TorchOED `[0.0, 0.5, 0.0, 0.5]` vs R `[0, 0.5, 0, 0.5]` (`results.json`, `r.json`)
- **Shared `d_optimality(weighted_information(F, w))`:** TorchOED `-8.317766166719338`, R `-8.317766166719338` (`results.json`)
- **R `Phi.best`:** `0.015625` (`1/64`, `r.json`); relative D-scale discrepancy `3.1086244689504383e-15` (threshold `<= 1e-10`)
- **Closed-form determinant `1/4096` error:** `1.463672932855431e-18` (threshold `<= 1e-12`)
- **Efficiency vs R:** `1.0` (threshold `>= 1 - 1e-8`)
- **Equivalence-theorem bound:** `1.0000000000000016` (threshold `>= 1 - 1e-9`)

No speed claim or cross-host timing comparison is made.
