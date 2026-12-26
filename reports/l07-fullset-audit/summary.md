# L07 Full-Set Certified Ratio CPU Audit (#2392, Items B7 & B8)

- **Code SHA run:** `ce7cd3e9cab3966521477bb1b42cc0854324d94d` (clean tree, `run.py` committed prior to execution)
- **Host / environment:** Colab `Intel(R) Xeon(R) CPU @ 2.00GHz` (T4 VM runtime, **no CUDA runs used**; pure CPU `torch.set_num_threads(1)`), Python `3.13.18`, PyTorch `2.14.1+cu130`.
- **Frozen check (`python benchmarks/s1/cases.py --check`):** `Verified 5 frozen S1 inputs.` (all 5 `[OK]`, recorded in `results.json`).
- **Arguments:** `maximin_design(F, crit, B=B, method="interior", screen=True, tol=1e-6)` with defaults `local_tol=1e-9`, `local_max_iter=100000`, `max_iter=10000`, and $B_k = I_2 + 0.5\, e_1 e_1^\top$ for I (matching PRs #2200, #2231, #2264, and `reports/s1-maximin-i/run.py`).
- **Total time:** **218.246 s wall** / **207.412 s CPU** (within the 30-min cap).
- **Results SHA-256 (LF):** `77fe9ae2c948c77fde173747e8fd32e73d638384fa0e281877bc57ccb4175111`.
- **Colab compute units:** `299.41 -> 299.41` (`< 0.01 CU`); runtime stopped (`0` active assignments).

## Results (B8) and Full-Set Coverage Check (B7)

| Case | Crit | $m$ | Wall (s) | CPU (s) | Cert (s) | Iters | `ratio_bound` | `ratio_bound_certified` | Screened | Lazy eval (last) | `w.numel()==m` | Full-set recompute diff |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| S1-M1 | D | 100,001 | 5.111 | 4.979 | 0.608 | 40 | 0.9999998794155971 | 0.9999998793480295 | 0 | 14,093 | `True` | `0.0` |
| S1-M1 | A | 100,001 | 9.012 | 8.960 | 0.594 | 50 | 0.9999997585604490 | 0.9999997584124526 | 7,038 | 3,437 | `True` | `0.0` |
| S1-M1 | I | 100,001 | 16.470 | 16.368 | 1.605 | 78 | 0.9999997259210759 | 0.9999997258062974 | 6,711 | 7,297 | `True` | `0.0` |
| S1-M2 | D | 1,000,001 | 35.007 | 34.776 | 7.646 | 65 | 0.9999997532829796 | 0.9999997532153447 | 0 | 146,171 | `True` | `0.0` |
| S1-M2 | A | 1,000,001 | 67.958 | 67.453 | 7.592 | 230 | 0.9999993860961164 | 0.9999993859828121 | 70,377 | 40,659 | `True` | `0.0` |

- **B7 verdict:** **PASS** on all 5/5 runs. In every run, `w.numel() == m`, and an independent call to `_maximin_ratio_certified_{d,a,i}(F, w, lam, local, bounds)` on the full `F` reproduces `sol["ratio_bound_certified"]` bit-identically (`recomputed_abs_diff = 0.0`).
- **Comparison with prior CHANGELOG-only (non-reference AMD host) entries:**
  - `S1-M2 D`: `0.9999997532153447` (frozen-hash Xeon 1t, this audit) vs `0.999999167496` (`CHANGELOG.md` #2200, non-ref AMD).
  - `S1-M2 A`: `0.9999993859828121` (frozen-hash Xeon 1t, this audit) vs `0.999999273764` (`CHANGELOG.md` #2231, non-ref AMD).
  - `S1-M1 I`: `0.9999997258062974` (frozen-hash Xeon 1t, this audit) vs `0.999999783696` (`CHANGELOG.md` #2264, non-ref AMD).
  Differences arise from the 1-ULP `torch.exp` difference on AMD AVX2 (#2097) and subsequent solver updates (warm-started interior sub-solves #2283, §332 leverage screening #2344/#2351); all entries exceed $1 - 10^{-6}$.
