# P8 Exit Experiment: 10⁶-Parameter Sensor Placement with Certified D/A Bounds (#1520)

## Provenance & Runtime
- **Base SHA:** `86635789a93649c78aaee87e0b3d88b659005613` (`STACKED ON #1568`, adding `probe_batch` to `sensor_a_certificate`)
- **Colab GPU:** `Tesla T4` (`14912.7 MiB` VRAM, Standard shape, session `sae-p8-1520`)
- **Versions:** Python `3.13.18`, PyTorch `2.14.1+cu130`, CUDA `13.0`, `Linux-6.6.159+-x86_64-with-glibc2.39`, `dtype=float64`, `torch_num_threads=1`
- **Total GPU wall time (`N = 40` + `N = 1000`):** `1031.89 s` (`17m 12s`), peak host RSS `1303.94 MB`
- **Colab CU:** `0.74 CU` for this task (`189.17 -> 188.43 CU`, verified `0` active assignments and `0.00 CU/hr` after `colab stop`; December total `~111.7 / 200 CU`, within the `<= 30 CU` task budget)
- **Artifact SHA-256 (verified before `colab stop`):**
  - `reports/p8-sensor-1e6/results.json`: `be2d5a6c5102908fec1d86cce5a87d8dfeaadf6a8e3653c6372a0b3b03071817`
  - `reports/p8-sensor-1e6/runtime.json`: `61824b318f2f9158cb8f73f20bf25ba03affca519f2c6846a139bf7e3f9b624d`
- **Prior CPU `N = 40` reference run (BLOCKED comment on #1520):** AMD Ryzen 7 4800H (8C/16T, 15.37 GB RAM, Python `3.14.6`, PyTorch CPU `float64`, base SHA `5722527c`) — all 6 dense verdicts `CONTAINS` (`d_relaxed = 88.967038`, `d_round = 49.081423`, `a_placement` relaxed `1.8898e-04`, binary `2.9709e-04`, `efficiency_lower = 0.999061`).

## Summary Table (`float64`, `Tesla T4` GPU)

| $N$ | $n = N^2$ | $\sigma^2$ | D relaxed (gap) | D bracket `[lower, upper]` ($\delta$) | D binary (upper / loss) | A relaxed / binary (lower / loss) | A cert `efficiency_lower` ($\delta$, probes, CG) | Total time |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 40 | 1,600 | `3.738706e-08` | `88.967038` (`9.985e-09`) | `[80.7084, 98.6465]` (`0.05`) | `49.081423` (`88.967038` / `39.885615`) | `1.889754e-04` / `2.970918e-04` (`1.888136e-04` / `1.082782e-04`) | `0.999056` (`0.05`, `2397`, `29`) | `190.15 s` |
| 1000 | 1,000,000 | `5.776429e-11` | `87.868798` (`9.909e-09`) | `[79.9887, 97.7684]` (`0.05`) | `49.756912` (`87.868798` / `38.111886`) | `1.660213e-04` / `2.716355e-04` (`1.658548e-04` / `1.057807e-04`) | `0.998898` (`0.05`, `2397`, `30`) | `841.06 s` |

- **$N = 1000$ memory of $U = A^{-1}G^\top$:** `1,600,000,000` bytes (`1525.88 MB`).

## Wall Time & Peak Memory per Step (`Tesla T4`, `float64`)

| Step | $N = 40$ wall (s) | $N = 40$ GPU peak (MB) | $N = 1000$ wall (s) | $N = 1000$ GPU peak (MB) | Notes |
|---|---:|---:|---:|---:|---|
| `build_U_K_K2` | `0.07` | `14.3` | `3.97` | `3633.2` | 2-D DST-I via `torch.fft.rfft` |
| `d_relaxed` (`sensor_placement`) | `0.83` | `12.7` | `0.63` | `1559.2` | `962` / `982` iters, `certified` |
| `d_logdet_bounds` | `0.58` | `171.5` | `192.03` | `4487.3` | `probes=4000`, `lanczos_steps=10`, `eta=0.1` |
| `d_gap_bound` | `0.08` | `28.3` | `34.27` | `12239.6` | `cg=29` / `29`, gap `3.464e-06` / `3.943e-06` |
| `d_round` | `0.05` | `12.3` | `0.02` | `1558.7` | `10` / `9` swaps, `local_optimum` |
| `a_placement` | `185.59` | `16.2` | `186.03` | `1562.6` | `2000` FW iters, `14` / `6` swaps |
| `a_certificate` | `1.02` | `48.3` | `424.11` | `10713.6` | `eps=0.1`, `delta=0.05`, `probes=2397`, `cg=29` / `30` |
| `dense_check` | `1.93` | `172.9` | — | — | Exact $n \times n$ dense `torch.linalg` + 2000 random subsets |

## $N = 40$ Dense Check Verdicts
- **DST-I vs dense `torch.linalg.solve`:** `rel_err(A^-1) = 1.121e-15`, `rel_err(A^-2) = 1.731e-15` (**PASS**, `<= 1e-12`).
- `d_bracket_contains_exact`: **CONTAINS** (`80.7084 <= 88.967038 <= 98.6465`, rel err `0.0`)
- `a_cert_contains_exact`: **CONTAINS** (`phi_lower = 1.713334e-04 <= 1.889754e-04`, `eff_lower = 0.999056`, rel err `4.337e-19`)
- `d_binary_matches_exact`: **CONTAINS** (rel err `0.0`)
- `a_binary_matches_exact`: **CONTAINS** (rel err `2.385e-18`)
- `d_upper_bounds_rand2000_and_greedy`: **CONTAINS** (`max_rand2000 = 46.8449`, `greedy = 48.8137`, `binary = 49.0814 <= 88.9670`)
- `a_lower_bounds_rand2000_and_greedy`: **CONTAINS** (`min_rand2000 = 3.296e-04`, `greedy = 3.041e-04`, `binary = 2.971e-04 >= 1.888e-04`)

## Next Change to Try
- Land the exponential (Hanson–Wright) probe-count bound from `[Math]` #1561 to reduce `sensor_logdet_bounds` probes from `4000` to `O(log(1/delta) / eta^2)` (targeting a ~5–10× wall-time reduction on the `192 s` Lanczos step at $n = 10^6$), and run `sensor_a_placement` on CPU for $m = 200$ (avoiding 80k small-matrix CUDA kernel launches, which took `186 s` on T4 vs `102 s` on CPU).

## P8 Exit Verdict
**P8 exit: MET (`N = 1000`, $n = 10^6$ completed end-to-end on Colab `Tesla T4` in `1031.89 s` / `0.74 CU` with default certified D/A bounds and all 6 $N = 40$ dense checks `CONTAINS`).**
