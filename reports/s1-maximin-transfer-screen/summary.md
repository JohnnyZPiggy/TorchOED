# Gate §325 S1 Transfer-Screening Measurement (#2303)

- **Code SHA run:** `3468fb7de400d65237f23b759b1f2d2ade14510d` (after committing §325 verbatim to `docs/P3_GATE.md`, LF SHA-256 `82f7053501462b72b839b8d7b7d84167f608777da1061c5ef96d604b2fc1d1e6`)
- **Host / environment:** Windows `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, PyTorch `2.15.0+cpu`, `torch.set_num_threads(1)`.
- **Frozen S1 check (`benchmarks/s1/cases.py --check`):** exit `1` — all 5 `[MISMATCH]` on Windows torch 2.15.0+cpu per #2097 (exact output in `results.json`).
- **Total script time:** **156.786 s wall** / **150.266 s CPU** (within the 30-min cap).
- **Frame access note:** `_active_set_frame()` walks caller frames (`sys._getframe(2)`) to read `F`, `M`, and `eval_idx` from `_maximin_active_set` without touching `src/`.

## Pre-registered Predictions (copied from Issue #2303)

- **P1:** §325 screens > 0 candidates in at least one call on some S1 run.
- **P2:** the §325 mask ⊇ the library mask in every call (correctness).
- **P3:** at `tol = 1e-10` on S1-M1 I, the K₊-only statistic minimum is < 1 in at least one call.

## Run Summary

| Run | `tol` | `reason` | `ratio_bound` | `ratio_bound_certified` | Iters | Calls | Wall (s) | CPU (s) | Flagged `w > 1e-12` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `S1-M1_I_1e-6` | 1e-6 | `certified` | 0.999999802057 | 0.999999801942 | 68 | 1 | 25.13 | 25.03 | 0 |
| `S1-M2_A_1e-6` | 1e-6 | `certified` | 0.999999212906 | 0.999999212793 | 64 | 2 | 47.95 | 47.64 | 0 |
| `S1-M1_I_1e-8` | 1e-8 | `max_iter` | 0.999999948860 | 0.999999948705 | 213 | 2 | 31.83 | 31.67 | 0 |
| `S1-M1_I_1e-10` | 1e-10 | `max_iter` | 0.999999869311 | 0.999999869153 | 400 | 2 | 45.22 | 44.95 | 0 |

## Per-Call Table

| Run | Call | `n_cand` | `|K₀|` | `|K₊|` | Removed | Lib | §325 | `stat_325_min` | `stat_kpos_min` | Gain (min/med/max) | Superset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|:-:|
| `S1-M1_I_1e-6` | 0 | 100,001 | 0 | 60 | 0 | 0 | 0 | 1687.4154 | 1687.4154 | — | True |
| `S1-M2_A_1e-6` | 0 | 1,000,001 | 0 | 60 | 0 | 0 | 0 | 1509.1501 | 1509.1501 | — | True |
| `S1-M2_A_1e-6` | 1 | 63,367 | 0 | 60 | 0 | 0 | 0 | 2881.8934 | 2881.8934 | — | True |
| `S1-M1_I_1e-8` | 0 | 100,001 | 0 | 60 | 0 | 0 | 0 | 1687.4155 | 1687.4155 | — | True |
| `S1-M1_I_1e-8` | 1 | 7,245 | 0 | 60 | 0 | 0 | 0 | 3031.5621 | 3031.5621 | — | True |
| `S1-M1_I_1e-10` | 0 | 100,001 | 0 | 60 | 0 | 0 | 0 | 1687.4155 | 1687.4155 | — | True |
| `S1-M1_I_1e-10` | 1 | 7,052 | 0 | 60 | 0 | 0 | 0 | 3031.4932 | 3031.4932 | — | True |

*Note:* Under the interior-point solver, every scenario multiplier satisfies `lam_k > 0` strictly (`|K₀| = 0`, `|K₊| = 60` in all 7 calls), so the §325 transfer step never triggers and `stat_325_min == stat_kpos_min`. No scenarios were removed (§325 (c)).

## Prediction Results

- **P1:** **MISS** — §325 screened `0` candidates in all 7 calls across all 4 runs.
- **P2:** **HIT** — `mask_325 ⊇ mask_lib` in all 7/7 calls (and `0` candidates had weight > `1e-12`).
- **P3:** **MISS** — at `tol = 1e-10` on S1-M1 I, `stat_kpos_min` was `1687.4155` (call 0) and `3031.4932` (call 1), both `>> 1`.

## Next change to try

Wait for `[Math] #2309` (gap threshold and sharper positive-multiplier term for §302/§323 screening): on S1 under interior-point solvers, strict `lam > 0` leaves `K₀` empty (`|K₊| = 60`), and tiny near-zero multipliers still hit the `(T·U·H)²` ceiling so the positive-multiplier statistic stays at `1509–3032` even at `tol = 1e-10`. Note that `S1-M1_I_1e-8` and `S1-M1_I_1e-10` hit `max_iter` (400 / 213 iters), so a tighter screening rule needs a sharper bound for *small positive* multipliers, not just exact `lam == 0`.

## Report File LF SHA-256

- `reports/s1-maximin-transfer-screen/run.py`: `9702009998b21521ca7aa404b9e2ccf18f3d065a8c8fc42dcc076c8a175a6fbf`
- `reports/s1-maximin-transfer-screen/results.json`: `2385cd3a1a9b21ac8f863c3b361953b3395ada742c0777f512ef20777bd703a2`
- `reports/s1-maximin-transfer-screen/summary.md`: `<self>`
