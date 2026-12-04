# CPU maximin_design scaling rerun (#888-postfix, #978)
Status: PARTIAL (10/18 calls); total wall 1800.04s (budget 1800s); start 2026-12-04T02:36:16.378137+00:00.
Source `5650cd11d47572f9365c1e465be33a24c2a0e9d7`; CPU AMD Ryzen 7 4800H (AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD), Python 3.14.6, torch 2.15.0+cpu, `torch.set_num_threads(1)`, run alone.
Frozen logistic features (#838), K in {2,8,32}, m in {100,1000}, D, seeds 0-2. Fresh cert (with `lam`) rtol 1e-12: 10/10 PASS; max `weight_sum_error`: 1.11e-16.
| K | m | Crit | n | Med. wall (s) | Med. ratio | Med. worst eff. |
|---:|---:|---|---:|---:|---:|---:|
| 2 | 100 | D | 3 | 36.2795 | 0.999992 | 0.982189 |
| 2 | 1000 | D | 3 | 81.9416 | 0.999951 | 0.982202 |
| 8 | 100 | D | 3 | 78.0915 | 0.997844 | 0.843885 |
| 8 | 1000 | D | 1 | 254.7148 | 0.997296 | 0.778048 |
Formerly failing cell (K=2, m=1000, D, seed=2): DONE (reason=max_iter, wall=122.85s, ratio=0.999951, cert=PASS, w_err=0.00e+00).
Note: local CPU timings (`AMD Ryzen 7 4800H`) are not comparable to Codex/Colab; command: `.venv\Scripts\python.exe reports/w23-maximin-scale-postfix/bench.py`.
