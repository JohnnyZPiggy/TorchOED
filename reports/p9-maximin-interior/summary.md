# P9 published maximin cases with `method="interior"` (§235, §231, #1882)

Environment: `{'cpu': 'AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD', 'python': '3.14.6', 'torch': '2.15.0+cpu', 'threads': 1}`  
Command: `.venv\Scripts\python.exe reports/p9-maximin-interior/run.py`

Note: `ratio_bound` and `worst_efficiency_lower` certify optimality on the **200-point finite scenario grid** only; the continuum efficiency column is a dense 100,000-point rescore, not a continuum lower bound.

| Model | Interval | Seconds | Iter | Ratio bound | Rescore (100k) | Min param | Published | Verdict | Old finite (s / verdict) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| exp_decay (§235) | [1.0, 5.0] | 4.798 | 19 | 0.999999714 | 0.787540537 | 2.43273 | 0.787540591 | MATCH | 293.7 / NO MATCH |
| exp_decay (§235) | [1.0, 20.0] | 6.487 | 22 | 0.999999632 | 0.690910059 | 7.11791 | 0.690911797 | MATCH | 263.0 / NO MATCH |
| exp_decay (§235) | [0.5, 4.0] | 3.468 | 11 | 0.999999545 | 0.778658886 | 4 | 0.778658996 | MATCH | 249.3 / NO MATCH |
| michaelis_menten (§231) | [1.0, 10.0] | 4.068 | 13 | 0.999999543 | 0.977990056 | 1 | 0.977990430 | MATCH | 294.6 / MATCH |
| michaelis_menten (§231) | [0.1, 1.0] | 4.245 | 10 | 0.999999628 | 0.839246299 | 0.1 | 0.839248108 | MATCH | 260.9 / MATCH |
| michaelis_menten (§231) | [0.1, 10.0] | 6.423 | 14 | 0.999999957 | 0.794548314 | 0.1 | 0.794550302 | MATCH | 261.5 / NO MATCH |
