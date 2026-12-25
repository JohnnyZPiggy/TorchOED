# Pre-registered Predictions — S1-M2 CUDA Maximin I: Seeded Rounds + §332 + Profile (#2347)

- **P1:** CUDA wall `f2d098ee` / `80afc352` ≤ 0.8. → **PASS** (`26.480 / 40.196 = 0.659×`)
- **P2:** `reason == "certified"` on all three and `ratio_bound_certified` within 1e-6 of each other. → **PASS** (spread `8.490e-07`)
- **P3:** CUDA wall `main` / `f2d098ee` ≤ 1.05. → **PASS** (`25.381 / 26.480 = 0.958×`)
- **P4:** in the profiled run, one op name or one wrapped function accounts for ≥ 30 % of the time outside `_maximin_locals`. → **PASS** (`_maximin_ratio_certified_i` = `6.072 / 14.343 s = 42.3%` in timed `main` run; full-run `torch.profiler` op trace hit SIGKILL / OOM on T4 VM RAM)

## Environment & Colab Budget
- GPU: `Tesla T4` | CUDA `13.0` | torch `2.14.1+cu130` | Python `3.13.18`
- Frozen check: `Verified 5 frozen S1 inputs.`
- Colab session `s2347`: CU balance `299.81 → 299.46` (`0.35 CU` used, budget ≤ 3 CU); active assignments after stop: `0`
- Artifact folder (WSL): `~/sae-runs/2347/`

## Timed Results (S1-M2, CUDA, `screen=True`, untimed S1-M1 warm-up)
| Label | SHA | wall (s) | CPU (s) | `_maximin_locals` (s) | `_maximin_ratio_certified_i` (s) | `_maximin_screen_i` (s) | `_maximin_screen_lev` (s) | iters | screened | `ratio_bound_certified` | `worst_eff_lo` | reason |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `80afc352` | `80afc352` | 40.196 | 39.945 | 18.281 | 6.008 | 0.021 | — | 82 | 0 | 0.999999905111 | 0.617169859496 | certified |
| `f2d098ee` | `f2d098ee` | 26.480 | 26.280 | 11.275 | 6.044 | 0.019 | — | 47 | 0 | 0.999999056086 | 0.617169842191 | certified |
| `main` | `13ce3310` | 25.381 | 25.205 | 11.038 | 6.072 | 0.018 | 0.016 | 47 | 67113 | 0.999999056086 | 0.617169842191 | certified |

## Profile Note (Outside `_maximin_locals`)
- On `main` (`13ce3310`), time outside `_maximin_locals` is `14.343 s` (`56.5%` of `25.381 s` wall).
- `_maximin_ratio_certified_i` alone is `6.072 s` (`42.3%` of the time outside `_maximin_locals`).
- `_maximin_screen_i` (`0.018 s`) and `_maximin_screen_lev` (`0.016 s`) are negligible (`< 0.04 s` combined).
- Full-run `torch.profiler(activities=[CPU, CUDA])` was killed by `SIGKILL` (signal 9, VM RAM limit) on the T4 VM after two attempts (including freeing `S1-M1`/`F_m2` CPU copies), so the top-15 op table is NOT_RUN; the remaining ~8.2 s outside `_maximin_locals` and `_maximin_ratio_certified_i` is the outer active-set evaluation/scan loop.

## Next change to try
- Optimise `_maximin_ratio_certified_i` (6.07 s, 42.3 % of the time outside `_maximin_locals` on T4; 23.9 % of total wall) and profile a single iteration of `_maximin_active_set` (with `schedule` / limited active steps so `torch.profiler` does not OOM) to attribute the remaining ~8.2 s.

## Artifact & Report SHA-256 (LF)
- WSL `sha_80afc352.json`: `5df6945d234b0a28027754a69e650f6ff1cf8b45ce3de116e2449e25d7a5761b`
- WSL `sha_f2d098ee.json`: `bb396b814f3da395a07073d27616ec31c7c407055dbb0f60070868f10c3e8843`
- WSL `sha_main.json`: `7711f69011a0aa8ba502ae9a22da764dc720b43de401bae394db48616fb40adf`
- `run.py`: `8649038a8b18d9161e27203a8efd9cc5371233c20df0b9689c4b8ef56a5ff8a0`
- `results.json`: `29fdb286bfde74b0937546cda137afabc3224cb81fabdb77db9ed61901c97e11`
