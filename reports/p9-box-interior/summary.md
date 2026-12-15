# P9 box continuum certificates with `master="interior"` (§231, §235, #1889)

Environment: `{'cpu': 'AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD', 'python': '3.14.6', 'torch': '2.15.0+cpu', 'threads': 1}`
Command: `.venv\Scripts\python.exe reports/p9-box-interior/run.py` (`eps=0.005`, `tol=1e-6`, `max_boxes=2048`, 240 s/row)

| Model | Interval | Seconds | Rounds | Boxes | Reason | [exp(L), exp(U)] | Rescore (100k) | Published | Contains pub? | Verdict |
|---|---|---:|---:|---:|---|---|---:|---:|---|---|
| michaelis_menten (§231) | [1.0, 10.0] | 75.75 | 12 | 1706 | max_boxes | [0.969223, 0.978079] | 0.977909048 | 0.977990430 | True | MATCH |
| michaelis_menten (§231) | [0.1, 1.0] | 43.23 | 12 | 92 | certified | [0.835549, 0.839638] | 0.838988987 | 0.839248108 | True | MATCH |
| michaelis_menten (§231) | [0.1, 10.0] | 97.71 | 12 | 1931 | max_boxes | [0.767036, 0.795456] | 0.793363396 | 0.794550302 | True | NO MATCH |
| exp | idx=0 | 240.02 | — | — | timeout_240s | — | — | — | — | TIMEOUT |
| exp | idx=1 | 79.23 | — | — | error | — | — | — | — | FAIL |
| exp | idx=2 | 240.03 | — | — | timeout_240s | — | — | — | — | TIMEOUT |
