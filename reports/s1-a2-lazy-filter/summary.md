# Scalar-Threshold Candidate Filter in `_lazy_a_scan` (#2318)

- **Base SHA:** `757df6ec2e8f704d585cda5a62c816a9d1ecd9ad` (`origin/main`, includes #2300).
- **Script run:** `reports/s1-a2-lazy-a-scan-profile/run.py` (unchanged), same host, same session, `torch.set_num_threads(1)`.
- **Host:** `AMD Ryzen 7 4800H with Radeon Graphics` (WSL Linux x86-64), Python `3.13.16`, PyTorch `2.15.0+cpu`, 1 thread.
- **Frozen S1-A2 check:** `S1-A2 shape=(100000, 10) seed=261002 sha256=d882789e90b2153a44a68b5d36a4c666009366ed46721a433419a221d3a067c9 [OK]` (S1-A1/A2/A3 `[OK]`; S1-M1/M2 `[MISMATCH]` on AMD AVX2 per #2097).
- **Weights equality (unprofiled base vs head):** `torch.equal` = **`True`** (`max |Δw| = 0.0`, `efficiency_bound` base `0.9999999990916505` vs head `0.9999999990916505`).
- **Iterations:** base `4041`, head `4041` (`scan_calls`: `4042` / `4042`).
- **Candidate counts (`cand`):**
  - base: `lazy_steps=4040`, `min=47`, `median=47.0`, `max=42540`, `sum=1518153`
  - head: `lazy_steps=4040`, `min=47`, `median=47.0`, `max=42540`, `sum=1518153`

## Before / After Profile (S1-A2, seconds)

| Phase | Base (s) | Head (s) | Δ (s) | Δ (%) |
|---|---:|---:|---:|---:|
| (a) `cholesky_inverse` / `H` | 0.3768 | 0.3390 | -0.0378 | -10.0% |
| (b) `_lazy_eps_a` + `solve` + `_lazy_eps_rho` | 2.0325 | 2.0132 | -0.0192 | -0.9% |
| (c) `W0` solve | 0.0728 | 0.0778 | +0.0050 | +6.9% |
| (d) candidate filter (`nonzero`) | 2.0690 | 1.2267 | -0.8423 | -40.7% |
| (e) `Wc` solve | 0.6019 | 0.4561 | -0.1458 | -24.2% |
| (f) full rescans | 0.0527 | 0.0402 | -0.0124 | -23.6% |
| Other | 1.0589 | 1.0135 | -0.0454 | -4.3% |
| **Scan total** | 6.2645 | 5.1665 | -1.0979 | -17.5% |
| **Unprofiled wall** | 9.0882 | 7.5814 | -1.5068 | -16.6% |
| Unprofiled CPU | 8.4436 | 6.9614 | -1.4822 | -17.6% |

- **Filter (d) change:** **`-0.8423 s` (`-40.7%`)**, from `2.0690 s` to `1.2267 s`.
- **Unprofiled wall change:** **`-1.5068 s` (`-16.6%`)**, from `9.0882 s` to `7.5814 s`.

## Next change to try

Look at `(b_eps_rho)` (`1.6137 s` on head) and the remaining `(d)` (`1.2267 s`, `keys >= thr` comparison + `nonzero` over `m = 100,000` every step) — reducing per-step `O(m)` work (e.g. caching/skipping `eps_rho` SVD or sorted/blocked key pruning) targets the two largest remaining parts of `_lazy_a_scan`.

## Report File LF SHA-256

- `reports/s1-a2-lazy-filter/results.json`: `0b07502b5dca5d1a2a7b5d33945c3674733e798e547ab2210701eee09577ecef`
- `reports/s1-a2-lazy-filter/summary.md`: `<self>`
