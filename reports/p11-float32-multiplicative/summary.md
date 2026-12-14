# P11 float32 Gram search and float64 finish

AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD, Windows-11-10.0.26300-SP0, Python 3.14.6, Torch 2.15.0+cpu, main 64f022fd8d73261da7f529eefa79ded61d1230be, eight Torch threads.

Run python reports/p11-float32-multiplicative/run.py with TorchOED importable. Seed 1738, tol=1e-6. Each measured row is a median of three after one warm-up.
Rows have a 285 s per-method limit and share a 19-minute aggregate budget.

| Candidates | Gram | Median seconds | Float32 updates | Float64 updates | Final bound |
|---:|---|---:|---:|---:|---:|
| 100000 | float64 | NOT_RUN (285 s limit) | — | — | — |
| 100000 | float32 | NOT_RUN (285 s limit) | — | — | — |
| 1000000 | float64 | NOT_RUN (285 s limit) | — | — | — |
| 1000000 | float32 | NOT_RUN (285 s limit) | — | — | — |

Speed-up at one million candidates could not be measured within the CPU budget.
