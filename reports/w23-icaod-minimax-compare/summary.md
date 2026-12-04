# W23 G2: `maximin_design` vs ICAOD 1.0.2 `minimax` on Michaelis–Menten (#916)

- **Source / env:** `28500d14a0badf12ebd18fde06a080a6617c0523`; CPU AMD Ryzen 7 4800H (1 thread); Python 3.14.6, torch 2.15.0+cpu.
- **Instance:** candidates `x = (0.1, 0.25, 0.4, 0.5, 0.75, 1.0)`, `V = 1`, `K in {0.5, 2.0}`, float64 `(2, 6, 2)`.
- **TorchOED (`maximin_design(F, "D")` defaults):** `reason = "certified"` in `3433` iterations; support `x = (0.25, 0.4, 1.0)` with weights `(0.240864501247116, 0.263456369041129, 0.495679129711755)`.
- **TorchOED metrics:** `ratio_bound = 0.9999990244273085`, `worst_efficiency_lower = 0.9501731983857011`, dense `torch.linalg.det` `R(w_T) = 0.9501731983856982` (per-scenario `0.9501732104836804`, `0.9501731983856982`).
- **Fresh `maximin_certificate(..., lam=res["lam"])`:** `NOT_RUN` (`lam` is not returned at `28500d14`; #973 / PR #976 not merged yet).
- **G2 target (`ratio_bound >= 1 - 1e-6`):** **PASS** (`0.9999990244273085 >= 0.999999`).
- **ICAOD 1.0.2 `minimax` side:** **NOT_RUN** across all three committed attempts (no R re-run): `reports/w23-icaod-minimax-mm/r.json` (#912, `NOT_RUN`, efficiency `1.05333023608651 > 1`), `reports/w23-icaod-localdes-probe/probe.json` -> `minimax` (#941, `NOT_RUN`, efficiency `1.05333023537509 > 1`), and `reports/w23-icaod-minimax-free/probe.json` (#957, `NOT_RUN`, `k=2` `1.09874710837296 > 1`, `k=3` `1.00788040338058 > 1`).
- **ICAOD `locally` cross-check (`probe.json` vs exact `xi_j*`):** `max |dx| = 1.0356e-08`, `max |dw| = 1.1082e-08`.
- **ICAOD `R(w_R)`, `maximin_certificate(F, w_R, "D")`, and MATCH verdict:** **NOT_RUN**.
- **Regeneration:** `.venv\Scripts\python.exe reports/w23-icaod-minimax-compare/compare.py` reproduces `results.json` byte-identically.
