# Phase S RQ3 / W26 Frozen CPU Baseline (#2014)
Host: AMD Ryzen 7 4800H (16 logical cores), Windows 11, Python 3.14.6, PyTorch 2.15.0+cpu · SHA `9f95b94b` (kept 4 `warmup1+5` rows from `a6169580`) · Cmd: `.venv\Scripts\python.exe reports/s1-cpu-baseline/run.py --session A && --session B`

| Row ID | Proto | Status | Median (s) | Min (s) | RSS+ (MB) | Iters | Reason | Cert |
|---|---|---|---:|---:|---:|---:|---|---:|
| `W1:float64:8t` | 1+5 | PASS | 48.889 | 47.561 | — | 19508 | certified | 0.9999991 |
| `W1:float32:8t` | 1+5 | PASS | 50.312 | 49.880 | — | 19508 | certified | 0.9999991 |
| `W2:float64:8t` | 1+5 | PASS | 198.170 | 194.798 | — | 23426 | certified | 0.9999990 |
| `W2:float32:8t` | 1+5 | FAIL | — | — | — | — | `ValueError` (unsupported `away` A) | — |
| `W3:float64:8t` | 1+3 | PASS | 206.391 | 206.382 | 0.0 | 6247 | certified | 0.9999990 |
| `W3:float32:8t` | 1+3 | PASS | 185.098 | 182.060 | 0.0 | 6247 | certified | 0.9999990 |
| `W4:float64:8t` | 1+3 | PASS | 1.514 | 1.509 | 0.0 | 30 | certified | 0.9999999 |
| `W5:float64:8t` | 1+3 | PASS | 8.633 | 8.578 | 0.0 | 4183 | certified | 1.0000000 |
| `W1:float64:1t` | 1+3 | PASS | 63.293 | 63.125 | 0.0 | 19508 | certified | 0.9999991 |
| `W1:float32:1t` | 1+3 | PASS | 63.937 | 63.809 | 0.0 | 19508 | certified | 0.9999991 |
| `W2:float64:1t` | 1+3 | NOT_RUN | — | — | — | — | expected > 300 s/call | — |
| `W2:float32:1t` | 1+3 | NOT_RUN | — | — | — | — | expected > 300 s/call; unsupported | — |
| `W3:float64:1t` | 1+3 | NOT_RUN | — | — | — | — | call cap 300 s exceeded (306.0 s) | — |
| `W3:float32:1t` | 1+3 | NOT_RUN | — | — | — | — | call cap 300 s exceeded (305.4 s) | — |
| `W4:float64:1t` | 1+3 | PASS | 1.419 | 1.370 | 0.0 | 30 | certified | 0.9999999 |
| `W5:float64:1t` | 1+3 | PASS | 7.770 | 7.641 | 0.0 | 4183 | certified | 1.0000000 |

On the predeclared RQ3 (a) workload W1 (`away` D, `tol=1e-6`), `gram="float32"` yields an end-to-end speedup ratio of 0.97× at 8 threads (48.889 s vs 50.312 s) and 0.99× at 1 thread (63.293 s vs 63.937 s), so the RQ3 (a) target of ≥ 1.5× is **not met** on this CPU (consistent with #1993 on CUDA).
On W2 (`away` A), `gram="float32"` fails as-is (`ValueError`: unsupported for `away` A), while `W2:float64:8t` takes 198.170 s and 1-thread W2 is NOT_RUN (expected > 300 s/call).
On W3 (`multiplicative` D), `gram="float32"` gives 1.12× at 8 threads (206.391 s vs 185.098 s, also below 1.5×), and both 1-thread settings hit the 300 s per-call cap (NOT_RUN).
For the float64 baselines, W4 (`maximin_design` interior active set, m=10 001, 60 scenarios) certifies in 1.514 s (8t) / 1.419 s (1t) in 30 iterations, and W5 (`kiefer_design` K3 q=-2, tol=1e-8) certifies in 8.633 s (8t) / 7.770 s (1t) in 4183 iterations.
