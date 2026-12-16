# Active-set vs full interior on stalled logistic maximin cells (#1992)
Library `cb1db8f7d50a`; CPU AMD Ryzen 7 4800H, Python 3.14.6, torch 2.15.0+cpu, 1 thread; command `.venv\Scripts\python.exe reports/p3-maximin-active-set-stalls/run.py`.
active set certified 1/7, full interior 1/7

| K | m | seed | Full reason / ratio / iter / s | Active reason / ratio / iter / rounds / |S| / s | Cert |
|---:|---:|---:|---|---|---|
| 2 | 100 | 1 | numerical / 0.99999739 / 177 / 25.54s | max_iter / 0.99999739 / 348 / 2 / 4 / 26.33s | PASS/PASS |
| 2 | 1000 | 0 | certified / 0.99999944 / 9 / 12.22s | certified / 0.99999988 / 27 / 3 / 157 / 11.93s | PASS/PASS |
| 2 | 1000 | 1 | max_iter / 0.99999735 / 200 / 51.97s | max_iter / 0.99999735 / 518 / 3 / 3 / 45.11s | PASS/PASS |
| 2 | 1000 | 2 | max_iter / 0.99999356 / 200 / 95.48s | max_iter / 0.99999356 / 682 / 4 / 3 / 91.38s | PASS/PASS |
| 8 | 1000 | 0 | TIMEOUT | TIMEOUT | NA/NA |
| 8 | 1000 | 1 | TIMEOUT | TIMEOUT | NA/NA |
| 8 | 1000 | 2 | TIMEOUT | TIMEOUT | NA/NA |
