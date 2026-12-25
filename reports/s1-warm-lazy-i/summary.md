# S1-M2 CUDA A Warm-Start Outer Profile + S1-M1/M2 CPU I §324 Lazy On/Off (#2287)

- **Library SHA:** `c38197d0fb702e8c6328e7dd6b5eb04dc069fcc1` (`origin/main`, includes PR #2280 `c87fa544`, PR #2281 `c79ad155`, PR #2283 `855ed338`)
- **GPU / Driver:** `Tesla T4`, NVIDIA driver `580.82.07`
- **CPU:** `Intel(R) Xeon(R) CPU @ 2.00GHz` (`torch.set_num_threads(1)`)
- **OS / Python / PyTorch / CUDA:** `Linux-6.6.159+-x86_64-with-glibc2.39` / `3.13.18` / `2.14.1+cu130` / CUDA `13.0`
- **Compute units:** `0.29 CU` this task (`348.94 -> 348.65 CU`; December ≈ `152.39` of `200`, target ≥ `150` met, hard stop `185`); **0 active assignments** confirmed after `colab stop`.
- **Frozen S1 input check:** `benchmarks/s1/cases.py --check` printed `Verified 5 frozen S1 inputs.` (`S1-M1` SHA-256 `fac1da0b640bf8e42ba7ed41dc3a9e0dff9f775a909a413f493747205b387a6f`; `S1-M2` SHA-256 `ac8c18711be6607188b509b2845d95a3a196d9f685f8009b4a4210ee3d7166f6`).
- **Artifact integrity:** `results.json` SHA-256 `f547a28cb41d889ae30ca6981720ab9a8beb10311bfe0989d9673c5dcca610ee` (LF, verified before `colab stop`).
- **Lazy switch:** `torchoed.solvers.interior_point._LAZY_MIN_M` (default `10000` for lazy on; set to `1000000000` for lazy off, matching `tests/test_maximin_lazy_i_324.py`).
- **Warm-start adapter note:** `reports/s1-cuda-a-outer-profile/run.py` (`#2274`) is imported directly without modification. Because `#2283` updated `_maximin_active_set` to call `solve_sub(F[:, S], tol * 0.3, w0, lam_prev)` (4 args) while `#2274`'s `wrapped_solve_sub` accepts 2 args `(Fs, sub_tol)`, `run.py` applies a thin `_run_phased_warm_compat` adapter that forwards `(w0, lam0)` (moved to CPU) into `_maximin_interior` while preserving `#2274`'s exact phase timers.

## Pre-Registered Predictions (copied verbatim from #2287 before results)

- **P1:** run 1, `solve_sub` time ≤ 0.8 × 16.16 s (`12.928 s`).
- **P2:** run 1 certifies, with `ratio_bound_certified ≥ 1 − 1e-6`.
- **P3:** on S1-M2 I, the lazy-on wall is ≤ 0.8 × the lazy-off wall.
- **P4:** on both I cases, `ratio_bound_certified` and `worst_efficiency_lower` for lazy on and lazy off agree to within `1e-12`.

### Verdicts

| ID | Criterion | Measured | Verdict |
|---|---|---|---|
| **P1** | `solve_sub ≤ 12.928 s` (0.8 × 16.16 s) | `6.010 s` (`0.372×` of `#2274`) | **HIT** |
| **P2** | `reason == "certified"` and `ratio_bound_certified ≥ 1 − 1e-6` | `certified`, `0.999999257327021` | **HIT** |
| **P3** | S1-M2 I lazy-on wall ≤ 0.8 × lazy-off wall | `220.590 s / 234.538 s = 0.941×` | **MISS** |
| **P4** | max \|diff\| on both I cases ≤ `1e-12` | `3.331e-16` (ratios: `0.0` / `0.0`) | **HIT** |

## Run 1: S1-M2 CUDA A Outer-Loop Phase Profile (vs #2274)

Single timed run after one untimed CUDA warm-up (`maximin_design(F_cuda, "A", method="interior", screen=True)`). Total wall `42.216 s`, CPU `42.031 s`, iterations **`70`** (vs `181` in `#2274`), `reason = certified`, `ratio_bound_certified = 0.999999257327021`, `worst_efficiency_lower = 0.6078174866438875`, `screened = 0`, `lazy_evals = [1000001, 62576, 40386]`.

| Phase | #2287 incl (s) | Calls | % outer | #2274 incl (s) | Ratio (#2287 / #2274) |
|---|---:|---:|---:|---:|---:|
| **Total wall** | **42.216** | 1 | — | 71.036 | 0.594× |
| **CPU seconds (process_time)** | **42.031** | — | — | — | — |
| `_maximin_locals` | 27.667 | 1 | — | 46.084 | 0.600× |
| **`wall - _maximin_locals` (outer)** | **14.549** | — | **100.0%** | **24.952** | **0.583×** |
| `_maximin_active_set` | 14.549 | 1 | 100.0% | 24.952 | 0.583× |
| `solve_sub` (warm-started CPU) | **6.010** | 3 | **41.3%** | **16.160** | **0.372×** |
| `_maximin_evaluate` (outer) | 3.230 | 5 | 22.2% | 3.360 | 0.961× |
| `_maximin_ratio_certified_a` | **4.839** | 1 | **33.3%** | 4.837 | 1.000× |
| `_maximin_lazy_upper` | 0.331 | 2 | 2.3% | 0.422 | 0.784× |
| `_maximin_screen_a` | 0.016 | 2 | 0.1% | 0.017 | 0.961× |
| `_score_envelope` | 0.004 | 3 | 0.0% | 0.005 | 0.805× |
| Other outer overhead | 0.119 | — | 0.8% | 0.150 | 0.794× |

`solve_sub` dropped from `16.160 s` to `6.010 s` (iterations `181 → 70`), cutting outer time by `41.7%`. `solve_sub` (`6.010 s`, `41.3%` of outer) and `_maximin_ratio_certified_a` (`4.839 s`, `33.3%` of outer, unchanged from `#2274`) remain the two largest outer phases. `_maximin_locals` was also `0.60×` on this VM (`27.667 s` vs `46.084 s`), so part of the `solve_sub` drop may be host speed; iterations `181 → 70` support the warm-start explanation.

## Run 2: S1-M1 and S1-M2 I, Colab CPU (`torch.set_num_threads(1)`)

`maximin_design(F, "I", B=B, method="interior", screen=True)` with `B_k = I₂ + 0.5·e₁e₁ᵀ`, one discarded warm-up on `S1-M1`, lazy switch `torchoed.solvers.interior_point._LAZY_MIN_M`.

**S1-M1 I iterations (warm-started on `main`):** **`80`** (vs `68` warm / `45` cold reported in the `#2278` handoff on the AMD host).

| Case | Lazy (`_LAZY_MIN_M`) | Wall (s) | CPU (s) | Iter | `lazy_evals` | `reason` | `ratio_bound_certified` | `worst_efficiency_lower` |
|---|---|---:|---:|---:|---|---|---:|---:|
| S1-M1 | OFF (`1000000000`) | 27.994 | 27.862 | 80 | `[100001, 100001]` | `certified` | `0.999999709104954` | `0.6171698414207017` |
| S1-M1 | ON (`10000`) | 27.933 | 27.799 | 80 | `[100001, 7307]` | `certified` | `0.999999709104954` | `0.6171698414207021` |
| S1-M2 | OFF (`1000000000`) | 234.538 | 233.279 | 112 | `[1000001, 1000001, 1000001]` | `certified` | `0.9999993240547866` | `0.6171698169926391` |
| S1-M2 | ON (`10000`) | 220.590 | 219.519 | 112 | `[1000001, 78911, 52964]` | `certified` | `0.9999993240547866` | `0.6171698169926393` |

Lazy-on vs lazy-off agreement:
- **S1-M1:** `|Δ ratio_bound_certified| = 0.0`, `|Δ worst_efficiency_lower| = 3.331e-16`, wall ratio `0.998×` (`−0.061 s`).
- **S1-M2:** `|Δ ratio_bound_certified| = 0.0`, `|Δ worst_efficiency_lower| = 2.220e-16`, wall ratio `0.941×` (`−13.949 s`).

Although §324 lazy scanning cuts the round `r ≥ 1` candidate evaluations on `S1-M2` by `92%–95%` (`1,000,001 → 78,911 → 52,964`), total end-to-end wall time drops by only `5.9%` because `_maximin_locals`, the initial full scan (`1,000,001`), the active-set sub-solves, and the final certified pass dominate the runtime.

## Next Change to Try

1. **Vectorise `_maximin_ratio_certified_a` (now `4.839 s`, `33.3%` of CUDA A outer time, unchanged from `#2274`):** `solve_sub` (`6.010 s`, `41.3%`) and `_maximin_ratio_certified_a` (`4.839 s`, `33.3%`, unchanged from `#2274`) remain the two largest outer phases; `_maximin_ratio_certified_a` is the larger one that the warm start did not touch.
2. **Profile S1-M2 I CPU wall breakdown:** verify what share of the `220.6 s` lazy-on runtime is in `_maximin_locals`, `solve_sub`, and the final certified I pass (since cutting `r ≥ 1` evaluations by ~94% only saved `13.9 s`).
