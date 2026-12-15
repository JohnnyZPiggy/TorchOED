# P11 float32 Gram search and float64 finish

Host: AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD (16 logical CPUs), Windows-11-10.0.26300-SP0, Python 3.14.6, Torch 2.15.0+cpu, 8 Torch threads, git base `f3b9ddfc3859f81384bccf56ebd78a7e7d1230a1`, unloaded single-benchmark workstation run.

Command: `.venv/Scripts/python.exe reports/p11-float32-multiplicative/run.py` (seeded `torch.randn(m, 10)` float64, seed=1738, `tol=0.0001`). Each row runs one warm-up plus the median of 3 timed calls when warm-up <= 120 s; otherwise the warm-up is recorded as a single run. Per-row limit 600 s, total <= 30 min.

| Candidates (m) | Gram | Wall time (s) | Float32 iters | Finish iters | Float32 s/iter | Finish s/iter | Final efficiency_bound |
|---:|---|---:|---:|---:|---:|---:|---:|
| 10,000 | float64 | 0.5136 (median of 3) | 0 | 729 | — | 0.0007042 | 0.999900084 |
| 10,000 | float32 | 0.5945 (median of 3) | 30 | 699 | 0.002148 | 0.0007567 | 0.999900084 |
| 100,000 | float64 | 31.64 (median of 3) | 0 | 2517 | — | 0.01257 | 0.999900096 |
| 100,000 | float32 | 38.96 (median of 3) | 34 | 2483 | 0.02884 | 0.0153 | 0.999900096 |

At m = 100,000, gram='float32' showed no wall-time speed-up over gram='float64' (38.96 s vs 31.64 s, 0.812x).
