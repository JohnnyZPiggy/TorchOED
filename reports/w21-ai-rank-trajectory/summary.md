# W21-G2/G3 A/I Rank-Update Accumulated Drift Trajectory (Issue #816)

- **Status:** PASS (10/10 invocations, 20/20 A/I trajectories, 80/80 checkpoints, `rtol=atol=1e-10` vs fresh dense)
- **Source SHA:** `2582ec39947adb6cf737363a87e579e6903d3b28` (`tools/bench_ai_rank_trajectory.py` commit `2582ec39947adb6cf737363a87e579e6903d3b28`, `tools/bench_ai_rank_update.py` commit `d4942313dfaf41f7249bcc0e53131a6589279900`)
- **Environment:** AMD Ryzen 7 4800H with Radeon Graphics, Windows 11, Python `3.14.6`, PyTorch `2.15.0+cpu`, 1 thread (`torch.set_num_threads(1)`, `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=1`)
- **Runtime:** `293.154 s` total wall time (budget `1500 s`, no timeout/error, cleanup clean with 0 residual owned processes); CPU load before/after invocations `4.46%–31.63%` (median `14.71%`)
- **Protocol:** `m in {10000, 100000}`, `seeds 0..4` in order, 10 invocations, both A and I, up to 200 `approximate_design(..., max_iter=1)` moves each without state refresh or repair. All 20 trajectories reached `actual_steps=200` (`stop_reason=MAX_STEPS`). Raw outputs in `results.json`; per-call telemetry in `runtime.json`.

## Accumulated Drift by Checkpoint (Max Absolute / Max Relative Norm across all 20 trajectories)

| Step | `H` | `R` | `s` | `tau` | `beta` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `1.421e-14` / `1.260e-15` | `2.043e-14` / `2.255e-15` | `1.023e-12` / `2.241e-15` | `4.263e-14` / `5.723e-16` | `2.776e-16` / `1.345e-15` |
| 50 | `5.507e-14` / `4.904e-15` | `7.550e-14` / `8.341e-15` | `4.150e-12` / `9.439e-15` | `1.563e-13` / `2.109e-15` | `9.714e-16` / `5.763e-15` |
| 100 | `9.770e-14` / `8.718e-15` | `1.288e-13` / `1.427e-14` | `6.196e-12` / `1.440e-14` | `3.411e-13` / `4.594e-15` | `1.721e-15` / `1.002e-14` |
| 200 | `1.847e-13` / `1.643e-14` | `2.540e-13` / `2.843e-14` | `9.550e-12` / `2.281e-14` | `4.832e-13` / `6.544e-15` | `2.831e-15` / `1.605e-14` |

## Step-200 Breakdown by `(m, criterion)` (Max Absolute / Max Relative Norm across 5 seeds)

| `m` | Crit | Steps | Ref `beta` range | `H` | `R` | `s` | `tau` | `beta` |
| ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | A | 200 | `0.2373–0.2551` | `6.22e-14` / `5.66e-15` | `6.04e-14` / `7.61e-15` | `2.33e-12` / `8.50e-15` | `1.85e-13` / `2.70e-15` | `1.14e-15` / `4.56e-15` |
| 10,000 | I | 200 | `0.2779–0.2955` | `6.87e-14` / `6.42e-15` | `8.53e-14` / `1.00e-14` | `2.91e-13` / `9.09e-15` | `1.07e-14` / `1.14e-15` | `1.28e-15` / `4.38e-15` |
| 100,000 | A | 200 | `0.1755–0.1772` | `1.58e-13` / `1.41e-14` | `2.04e-13` / `2.28e-14` | `9.55e-12` / `2.28e-14` | `4.83e-13` / `6.54e-15` | `2.83e-15` / `1.61e-14` |
| 100,000 | I | 200 | `0.2150–0.2167` | `1.85e-13` / `1.64e-14` | `2.54e-13` / `2.84e-14` | `7.39e-13` / `1.61e-14` | `5.15e-14` / `5.20e-15` | `2.11e-15` / `9.81e-15` |

## Scope & Caveats

- Across these 200 unrefreshed moves, all elementwise comparisons passed at rtol=atol=1e-10. Maximum absolute discrepancy was 9.550e-12 and maximum relative max-norm discrepancy was 2.843e-14; these diagnostics have different scales and are not an interval guarantee.
- This is accumulated-drift evidence only, not a full-solver speedup claim or a production certificate; timings are host-local (AMD Ryzen 7 4800H) and not compared with Codex or Colab.
- All source and script files remained read-only; no state refresh, tolerance change, or source adoption was performed.
