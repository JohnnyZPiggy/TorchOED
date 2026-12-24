# S1-A2 / S1-A3 Lazy A Certification Cost Profile (#2276)

- **Code SHA run:** `03e1e897424745c48e66ab6820857822a8970e60` (base: `fdf23d4d2c74112ad154e95023a96214dbe0c3d4`)
- **Host / environment:** WSL Linux `AMD Ryzen 7 4800H with Radeon Graphics`, Python `3.13.16`, PyTorch `2.15.0+cpu`, `torch.set_num_threads(1)` (`~/venv-s1-cpu/bin/python`).
- **Frozen check (`benchmarks/s1/cases.py --check`):** `S1-A1 [OK]`, `S1-A2 [OK]`, `S1-A3 [OK]`; `S1-M1`/`S1-M2` `[MISMATCH]` on AMD AVX2 per #2097 (full output recorded in `results.json`).
- **Total time (parent process):** **258.483 s wall** / **154.793 s CPU** (within the 30-min cap; `base_wall_s` was measured in detached git-worktree subprocesses and includes Python/torch startup).
- **Uncertified method:** identical to the #2255 handoff — monkeypatch `_lazy_eps_a = 0`, `_lazy_eps_rho = (1e-9, svdvals(X)[0]^2)`, `_F64_U = 0`, `_gamma = 0`.
- **Change:** `_lazy_eps_rho` returns `(eps_rho, rho_hat)` reusing `s_max * s_max` from `_svd_norm_upper(X)`; `_lazy_a_scan` drops the separate `torch.linalg.svdvals(X)` call when `H` is finite. No other duplicated computation in `_lazy_a_scan` was removed.

## Results

| Case | Base wall (s) | Head wall (s) | Head CPU (s) | Uncertified wall (s) | Uncertified CPU (s) | Head / uncertified | Head iters | Uncert iters | Max `|Δw|` vs base |
|---|---|---|---|---|---|---|---|---|---|
| S1-A2 | 11.045 | 9.266 | 8.537 | 6.926 | 6.573 | **1.338×** | 4041 | 4041 | 0.0 |
| S1-A3 | 71.819 | 69.440 | 65.891 | 66.170 | 62.636 | **1.049×** | 6658 | 6658 | 0.0 |

Note: on S1-A2, `head_wall_s` (9.266 s) includes local Python profiling wrapper overhead (`_run_profiled_head`).

## S1-A2 `_lazy_a_scan` Profile (4,042 calls)

| Part | Time (s) | Share of `_lazy_a_scan` |
|---|---|---|
| `_svd_norm_upper` | 1.398 | 21.0% |
| `_lazy_eps_rho` residual (excl. `_svd_norm_upper`) | 0.322 | 4.8% |
| `torch.linalg.solve` | 0.214 | 3.2% |
| `_lazy_eps_a` | 0.210 | 3.2% |
| Scan / other (residual: total minus measured parts; contains p×p B/e/H setup and candidate `solve_triangular` scan over all m candidates) | 4.519 | 67.8% |
| **Total `_lazy_a_scan`** | **6.664** | **100.0%** |

## Pre-registered Predictions

- **P1:** **MISS** — S1-A2 `head / uncertified = 1.338×` (`> 1.10×`).
- **P2:** **HIT** — S1-A3 `head / uncertified = 1.049×` (`<= 1.10×`).
- **P3:** **HIT** — `max_weight_diff_vs_base = 0.0` on both S1-A2 and S1-A3 (`<= 1e-12`).

## Next change to try

The largest profile part is **"Scan / other" (4.519 s, 67.8% of `_lazy_a_scan`)**, a residual (total minus measured parts) covering the p×p B/e/H setup and the candidate `solve_triangular` scan over all m candidates. The uncertified run pays this residual too, so the certification-specific target is `_svd_norm_upper` (1.398 s, 21.0% of `_lazy_a_scan`). Because `rho_hat` now comes from that SVD and near `X ≈ I` the cheap bounds give `ε_ρ ≈ 3e-5` to `0.17` per step (`sqrt(s1·sinf)`) or `≈ p − 1` (Frobenius) versus `≈ 1.2e-11` for §321 (forcing re-anchors within a few steps), do not replace the SVD with a cheap bound — profile the candidate `solve_triangular` scan inside the residual first.
