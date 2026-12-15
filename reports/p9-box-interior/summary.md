# P9 box continuum certificates with `master="interior"` (§231, §235, #1889)

Environment: `{'cpu': 'AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD', 'python': '3.14.6', 'torch': '2.15.0+cpu', 'threads': 1}`
Command: `.venv\Scripts\python.exe reports/p9-box-interior/run.py` (`eps=0.005`, `tol=1e-6`, `max_boxes=16384`, metric-whitened bounds (§204, §206), 600 s/row)

| Model | Interval | Seconds | Rounds | Boxes | Reason | [exp(L), exp(U)] | Rescore (100k) | Published | Contains pub? | Verdict |
|---|---|---:|---:|---:|---|---|---:|---:|---|---|
| michaelis_menten (§231) | [1.0, 10.0] | 86.98 | 13 | 2267 | certified | [0.973175, 0.978039] | 0.977947701 | 0.977990430 | True | MATCH |
| michaelis_menten (§231) | [0.1, 1.0] | 31.55 | 12 | 92 | certified | [0.835549, 0.839638] | 0.838988986 | 0.839248108 | True | MATCH |
| michaelis_menten (§231) | [0.1, 10.0] | 207.63 | 15 | 2841 | certified | [0.790941, 0.794885] | 0.794181711 | 0.794550302 | True | MATCH |
| exp_decay (§235) | [1.0, 5.0] | 25.34 | 10 | 124 | certified | [0.784241, 0.787984] | 0.787500343 | 0.787540591 | True | MATCH |
| exp_decay (§235) | [1.0, 20.0] | 67.19 | 14 | 259 | certified | [0.687772, 0.691134] | 0.690756314 | 0.690911797 | True | MATCH |
| exp_decay (§235) | [0.5, 4.0] | 31.25 | 10 | 78 | certified | [0.775162, 0.778855] | 0.778582198 | 0.778658996 | True | MATCH |
