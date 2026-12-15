# P11 away-step Frank-Wolfe float32 search and float64 finish (§246, §253)

Host: AMD Ryzen 7 4800H with Radeon Graphics (16 logical CPUs), Windows-11-10.0.26300-SP0, Python 3.14.6, Torch 2.15.0+cpu, 8 Torch threads, git base `2b9d7b6b0da9a89f7fd7c522c926e46bcdd1ee45`, unloaded single-benchmark workstation run.

Command: `.venv/Scripts/python.exe reports/p11-float32-away/run.py` (seeded `torch.randn(m, 10)` float64, seed=1784, `tol=0.0001`). Each row runs one warm-up plus the median of 3 timed calls when warm-up <= 120 s; otherwise the warm-up is recorded as a single run. Per-row limit 600 s, total <= 30 min.

| Candidates (m) | Gram | Wall time (s) | Float32 iters | Finish iters | Float32 s/iter | Finish s/iter | Final efficiency_bound |
|---:|---|---:|---:|---:|---:|---:|---:|
| 10,000 | float64 | 0.255 (median of 3) | 0 | 260 | — | 0.000979 | 0.999907728 |
| 10,000 | float32 | 0.8348 (median of 3) | 269 | 0 | 0.003096 | — | 0.999911826 |
| 100,000 | float64 | 5.814 (median of 3) | 0 | 1538 | — | 0.003778 | 0.999901841 |
| 100,000 | float32 | 8.014 (median of 3) | 176 | 1362 | 0.0177 | 0.003621 | 0.999901843 |

At m = 100,000, gram='float32' showed no wall-time speed-up over gram='float64' (8.014 s vs 5.814 s, 0.726x).
