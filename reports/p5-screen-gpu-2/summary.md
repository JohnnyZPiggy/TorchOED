# P5 GPU Benchmark — Screened Multiplicative & Away-Step D on CUDA to `m = 10^7` (#1483)

- **Library pin (`source_sha`):** `6f52080a733f242dd22a11dd569ba1c2137a26d1` (contains #1475 merge `94aed90f`)
- **Frozen driver commit (`driver_commit`):** `462e821f8cec756dc44f78521fd7ca8ccf59add7`
- **Results SHA-256:** `0c37d7dd973706524880135d696e914e94ffe654562381c5e0a86aec47058db7` (`13265` bytes)
- **Hardware:** `NVIDIA L4` (`23034 MiB`, driver `580.82.07`), CPU `Intel(R) Xeon(R) CPU @ 2.20GHz` (12 threads)
- **Software:** Python `3.13.18`, PyTorch `2.14.1+cu130`, CUDA `13.0`
- **Compute units:** **0.91 CU** (`190.30 -> 189.39`, task budget `<= 30 CU`; December cumulative `~110.9 / 200 CU`, target `>= 150`, hard `185`), `science_seconds = 1240.55 s`, active assignments after stop: **0**
- **Candidates:** `F = torch.randn(m, 10, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)` (generated on CPU, moved to device), criterion `D`, `tol = 1e-6`, `ROW_CAP = 1200 s`
- **Active rows note:** For `method="multiplicative"`, surviving weights remain strictly positive so `support_size` (`w > 0`) equals the final active row count. For `method="away"`, `approximate_design` does not expose `len(active)` directly, so `support_size` is reported alongside `NOT_EXPOSED`.

## Key findings

1. **18/18 rows PASS** after the #1475 element-budget fix (`0` errors, `0` timeouts). All 8 screened vs unscreened pairs satisfy `|Δ value| <= 1e-8` (max `1.04e-11`) and `efficiency_bound >= 1 - 1e-6`.
2. **At `m = 10^7` (CUDA L4, seed 0):**
   - `multiplicative` with `screen_every=10` converges in **34.24 s** (`6367` iters, pruned `10^7 -> 45` active rows) vs **822.66 s** unscreened — a **24.02× speedup** with `|Δ value| = 0.0` and `max |Δw| = 2.55e-15`.
   - `away` with `screen_every=10` converges in **33.33 s** (`3058` iters, support `40`) vs **89.74 s** unscreened — a **2.69× speedup** with `|Δ value| = 2.13e-14` and `max |Δw| = 3.05e-15`.
3. **At `m = 10^6` (CUDA L4, seeds 0–2 medians):**
   - `multiplicative`: `screen_every=10` **19.74 s** vs `screen_every=0` **39.99 s** (**2.03× speedup**; active rows pruned to 36–44 vs 57k–71k).
   - `away`: `screen_every=10` **13.39 s** vs `screen_every=0` **6.29 s** (**0.47×**, screening overhead dominates on 1M rows because rank-1 updates are already fast and screening resets `H`).
4. **Same-host CPU vs CUDA (`m = 10^6`, seed 0, `screen_every=10`):** Once screening shrinks the active set from `10^6` to ~42 rows, 12-thread Xeon CPU runs in **1.83 s** (`multiplicative`) / **1.75 s** (`away`) vs **20.98 s** / **13.39 s** on L4 CUDA (`CPU/CUDA = 0.087×` / `0.131×`), because CUDA kernel-launch latency dominates on `42 × 10` tensors.

## Full results (18/18 PASS)

| `m` | Seed | Method | `screen_every` | Device | Status | Wall (s) | Iters | Active / Support | `value` (`log det M`) | D-eff bound | Peak GPU (MB) |
|---:|---:|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1,000,000 | 0 | multiplicative | 10 | cuda | PASS | 20.982 | 4395 | 42 / 42 | 13.87367517 | 0.99999900 | 281.0 |
| 1,000,000 | 0 | multiplicative | 0 | cuda | PASS | 56.456 | 4395 | 60561 / 60561 | 13.87367517 | 0.99999900 | 272.5 |
| 1,000,000 | 0 | away | 10 | cuda | PASS | 13.395 | 1960 | NOT_EXPOSED / 41 | 13.87367518 | 0.99999901 | 448.5 |
| 1,000,000 | 0 | away | 0 | cuda | PASS | 6.287 | 1960 | NOT_EXPOSED / 41 | 13.87367518 | 0.99999901 | 368.5 |
| 1,000,000 | 1 | multiplicative | 10 | cuda | PASS | 19.495 | 2443 | 36 / 36 | 14.08561846 | 0.99999900 | 287.6 |
| 1,000,000 | 1 | multiplicative | 0 | cuda | PASS | 31.402 | 2443 | 57479 / 57479 | 14.08561846 | 0.99999900 | 272.5 |
| 1,000,000 | 1 | away | 10 | cuda | PASS | 12.603 | 1506 | NOT_EXPOSED / 36 | 14.08561846 | 0.99999901 | 448.5 |
| 1,000,000 | 1 | away | 0 | cuda | PASS | 4.853 | 1506 | NOT_EXPOSED / 36 | 14.08561846 | 0.99999901 | 368.5 |
| 1,000,000 | 2 | multiplicative | 10 | cuda | PASS | 19.736 | 3115 | 44 / 44 | 13.52488249 | 0.99999900 | 288.8 |
| 1,000,000 | 2 | multiplicative | 0 | cuda | PASS | 39.991 | 3115 | 70621 / 70621 | 13.52488249 | 0.99999900 | 272.5 |
| 1,000,000 | 2 | away | 10 | cuda | PASS | 13.734 | 2391 | NOT_EXPOSED / 43 | 13.52488250 | 0.99999902 | 448.5 |
| 1,000,000 | 2 | away | 0 | cuda | PASS | 7.652 | 2391 | NOT_EXPOSED / 43 | 13.52488250 | 0.99999902 | 368.5 |
| 1,000,000 | 0 | multiplicative | 10 | cpu | PASS | 1.828 | 4395 | 42 / 42 | 13.87367517 | 0.99999900 | 0.0 |
| 1,000,000 | 0 | away | 10 | cpu | PASS | 1.750 | 1960 | NOT_EXPOSED / 41 | 13.87367518 | 0.99999901 | 0.0 |
| 10,000,000 | 0 | multiplicative | 10 | cuda | PASS | 34.244 | 6367 | 45 / 45 | 14.92683438 | 0.99999900 | 3064.7 |
| 10,000,000 | 0 | away | 10 | cuda | PASS | 33.329 | 3058 | NOT_EXPOSED / 40 | 14.92683457 | 0.99999905 | 4408.5 |
| 10,000,000 | 0 | away | 0 | cuda | PASS | 89.740 | 3058 | NOT_EXPOSED / 40 | 14.92683457 | 0.99999905 | 3608.5 |
| 10,000,000 | 0 | multiplicative | 0 | cuda | PASS | 822.659 | 6367 | 324864 / 324864 | 14.92683438 | 0.99999900 | 2648.5 |

## Screened (`screen_every=10`) vs unscreened (`screen_every=0`) agreement (CUDA L4)

| `m` | Seed | Method | `max |Δw|` | `|Δ value|` | Speedup (`s=0 / s=10`) | PASS (`|Δ value| <= 1e-8` & `eb >= 1-1e-6`) |
|---:|---:|---|---:|---:|---:|---|
| 1,000,000 | 0 | multiplicative | `1.16e-09` | `1.04e-11` | 2.69× | PASS |
| 1,000,000 | 0 | away | `7.91e-16` | `1.42e-14` | 0.47× | PASS |
| 1,000,000 | 1 | multiplicative | `1.46e-10` | `5.05e-12` | 1.61× | PASS |
| 1,000,000 | 1 | away | `3.16e-15` | `4.26e-14` | 0.39× | PASS |
| 1,000,000 | 2 | multiplicative | `1.50e-11` | `9.91e-13` | 2.03× | PASS |
| 1,000,000 | 2 | away | `4.48e-16` | `1.78e-15` | 0.56× | PASS |
| 10,000,000 | 0 | multiplicative | `2.55e-15` | `0.00e+00` | **24.02×** | PASS |
| 10,000,000 | 0 | away | `3.05e-15` | `2.13e-14` | **2.69×** | PASS |

## Same-host CPU vs CUDA agreement (`m = 10^6`, seed 0, `screen_every=10`)

| Method | `max |Δw|` | `|Δ value|` | CPU (s) | CUDA L4 (s) | CPU / CUDA ratio |
|---|---:|---:|---:|---:|---:|
| multiplicative | `4.16e-17` | `1.78e-15` | 1.828 | 20.982 | 0.087× (CPU 11.5× faster) |
| away | `3.58e-16` | `3.55e-15` | 1.750 | 13.395 | 0.131× (CPU 7.65× faster) |

## Next change to try

1. **Small-active-set CPU handoff on CUDA:** Once `screen_every > 0` shrinks the active set below a small threshold (e.g., `active.numel() <= 4096`), move `(F_act, w)` to CPU to finish the remaining thousands of tiny `40 × 10` iterations without CUDA kernel-launch latency (potentially cutting `m = 10^6` and `m = 10^7` CUDA screened wall time from ~13–34 s down to ~2–5 s).
2. **Stop screening after active-set stabilization:** In `away` at `m = 10^6`, calling `screen_d` every 10 iterations adds ~7 s of overhead because rank-1 updates are already ~3 ms/iter; skipping further screening once two consecutive passes prune 0 rows (or doubling the screening interval when 0 rows are pruned) removes the `m = 10^6` slowdown while preserving the `24.0×` (`multiplicative`) and `2.69×` (`away`) speedups at `m = 10^7`.
3. **Reuse `M` and `d` on screening steps** inside `_multiplicative_design` and `away` instead of recomputing `F_act.mT @ (w[:, None] * F_act)` and `solve_triangular` inside `screen_d`.
