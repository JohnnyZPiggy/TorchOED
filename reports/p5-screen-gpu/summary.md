# P5 GPU Benchmark — `approximate_design(screen_every=10)` Multiplicative D to `m = 10^7` (#1449)

- **Library pin (`source_sha`):** `ac5f01491114663fb9ce05665c78152800b4e28c`
- **Frozen driver commit (`driver_commit`):** `81164ee9c4b55bb598035ec6c3103ccc71cd12fb`
- **Results SHA-256:** `c2b4eea7b73d70aec15ddf2c851dc836621c8cd17ad859db6a30a52fcb1acea4` (19514 bytes)
- **Hardware:** Tesla T4 (`15360 MiB`, driver `580.82.07`), CPU `Intel(R) Xeon(R) CPU @ 2.00GHz` (2 threads)
- **Software:** Python `3.13.18`, PyTorch `2.14.1+cu130`, CUDA `13.0`
- **Compute units:** `1.58 CU` (`191.88 -> 190.30`, budget `<= 30 CU`), `science_seconds = 4146.93 s`, active assignments after stop: `0`
- **Candidates:** `F = torch.randn(m, 10, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)` (generated on CPU, moved to device), `tol = 1e-6`, `ROW_CAP = 1200 s`
- **Active rows column:** `approximate_design` does not expose final active rows in its return dict (`NOT_RUN` recorded).

## Key finding — `screen_every=10` fails for `m * p > 1_000_000`

All 9 `screen_every=10` rows (`m = 10^6` CPU/CUDA × 3 seeds and `m = 10^7` CUDA × 3 seeds) failed immediately at iteration 10 with `ValueError: (dimension) exceeds output element budget/int64 limit`. Root cause: `_multiplicative_design` calls `screen_d(F_act, w)` (`src/torchoed/certificates/screening.py:15`), which calls `weighted_information(F, weights)` using its default `max_elements=1_000_000`. Whenever `m * p > 1_000_000` (here `10^7` and `10^8`), `_validation.budget(F.shape, max_elements)` rejects the already-materialized `F` on both CPU and CUDA.

## Results at `m = 10^6` (CPU vs CUDA, seeds 0, 1, 2)

| Seed | `screen_every` | Device | Status | Wall (s) | Iters | Active rows | D-eff bound | `log det M` | Reason | Peak GPU (MB) |
|---:|---:|---|---|---:|---:|---|---:|---:|---|---:|
| 0 | 10 | cuda | BLOCKED (`ValueError`) | 0.99 | — | NOT_RUN | — | — | element budget | — |
| 1 | 10 | cuda | BLOCKED (`ValueError`) | 0.45 | — | NOT_RUN | — | — | element budget | — |
| 2 | 10 | cuda | BLOCKED (`ValueError`) | 0.46 | — | NOT_RUN | — | — | element budget | — |
| 0 | 10 | cpu | BLOCKED (`ValueError`) | 2.04 | — | NOT_RUN | — | — | element budget | 0.0 |
| 1 | 10 | cpu | BLOCKED (`ValueError`) | 1.97 | — | NOT_RUN | — | — | element budget | 0.0 |
| 2 | 10 | cpu | BLOCKED (`ValueError`) | 1.95 | — | NOT_RUN | — | — | element budget | 0.0 |
| 0 | 0 | cuda | PASS | 198.81 | 4395 | NOT_RUN | 0.99999900 | 13.873675 | converged | 272.5 |
| 1 | 0 | cuda | PASS | 111.14 | 2443 | NOT_RUN | 0.99999900 | 14.085618 | converged | 272.5 |
| 2 | 0 | cuda | PASS | 141.65 | 3115 | NOT_RUN | 0.99999900 | 13.524882 | converged | 272.5 |
| 0 | 0 | cpu | PASS | 1009.68 | 4395 | NOT_RUN | 0.99999900 | 13.873675 | converged | 0.0 |
| 1 | 0 | cpu | PASS | 566.10 | 2443 | NOT_RUN | 0.99999900 | 14.085618 | converged | 0.0 |
| 2 | 0 | cpu | PASS | 728.06 | 3115 | NOT_RUN | 0.99999900 | 13.524882 | converged | 0.0 |

### Same-host CPU vs CUDA agreement at `m = 10^6`, `screen_every=0`

| Seed | `max |Δw|` | `|Δ log det|` | CPU / CUDA speedup |
|---:|---:|---:|---:|
| 0 | `1.73e-17` | `1.78e-15` | 5.08× |
| 1 | `3.47e-17` | `0.00e+00` | 5.09× |
| 2 | `3.47e-17` | `0.00e+00` | 5.14× |

Median at `m = 10^6, s = 0`: **141.65 s** (CUDA T4) vs **728.06 s** (2-thread Xeon CPU), **5.14×** speedup, identical iteration counts (`3115` median).

## Results at `m = 10^7` (CUDA T4)

| Seed | Method | `screen_every` | Status | Wall (s) | Iters | Active rows | D-eff bound | `log det M` | Reason | Peak GPU (MB) |
|---:|---|---:|---|---:|---:|---|---:|---:|---|---:|
| 0 | multiplicative | 10 | BLOCKED (`ValueError`) | 4.77 | — | NOT_RUN | — | — | element budget | — |
| 1 | multiplicative | 10 | BLOCKED (`ValueError`) | 4.76 | — | NOT_RUN | — | — | element budget | — |
| 2 | multiplicative | 10 | BLOCKED (`ValueError`) | 4.78 | — | NOT_RUN | — | — | element budget | — |
| 0 | multiplicative | 0 | BLOCKED (`RowTimeout`) | 1200.26 | — | NOT_RUN | — | — | 1200s row cap | — |
| 0 | away | 0 | PASS | 150.59 | 3058 | NOT_RUN | 0.99999905 | 14.926835 | converged | 3608.5 |

## Next change to try

1. Remove the `1_000_000` element-budget check inside `screen_d` (and `screen_maximin`/`screen_kiefer`/`screen_e`) by computing `M = F.mT @ (weights[:, None] * F)` directly (or passing `max_elements=F.numel()` to `weighted_information`), matching `_multiplicative_design` which already operates on `F` without a `1_000_000` cap.
2. Optionally reuse `M` and `d` already computed in `_multiplicative_design` on screening steps instead of recomputing `weighted_information` + Cholesky + triangular solve inside `screen_d`, avoiding a duplicate `O(m p^2)` pass every `screen_every` iterations.
3. Re-run this exact protocol on CUDA after the fix to measure actual `screen_every=10` speedup vs `s=0` and `method="away"` at `m = 10^6` and `10^7`.
