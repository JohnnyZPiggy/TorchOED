# CPU maximin_design scaling curve (#888)
Status: PARTIAL (14/54 calls); total wall 1800.07s (budget 1800s); start 2026-12-03T23:32:47.084221+00:00.
Source `40538fe5dd74c480a002acc5612d7a0df331e152`; CPU AMD Ryzen 7 4800H (AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD), Python 3.14.6, torch 2.15.0+cpu, `torch.set_num_threads(1)`, run alone.
Frozen logistic features (#838), K in {2,8,32}, m in {100,1000,10000}, seeds 0-2, defaults for D/A. Fresh `maximin_certificate(F, w, c)` rtol 1e-12: 0/14 PASS.
| K | m | Crit | n | Med. wall (s) | Med. ratio | Med. worst eff. |
|---:|---:|---|---:|---:|---:|---:|
| 2 | 100 | D | 3 | 36.0705 | 0.999992 | 0.982189 |
| 2 | 100 | A | 3 | 41.8724 | 0.998766 | 0.978592 |
| 2 | 1000 | D | 2 | 63.1728 | 0.998988 | 0.921250 |
| 2 | 1000 | A | 3 | 111.7040 | 0.998734 | 0.978732 |
| 2 | 10000 | D | 3 | 117.1486 | 0.999490 | 0.982048 |

Notes:
- Partial stop: 14 DONE (1 certified, 13 `max_iter` 10000), 1 ERROR (`K=2, m=1000, D, seed=2`: `ValueError: weights must sum to 1 at batch index 0` in `maximin_design`), 1 TIMEOUT (`K=2, m=10000, A, seed=0` at 1800s cap), 38 NOT_RUN (remaining `K=2,8,32` cells).
- Fresh `maximin_certificate(F, weights, c)` uses default uniform `lam = 1/K`, whereas `maximin_design` computes `ratio_bound` with its internal softmax `lam` (not returned); hence `cert_ratio_check` is 0/14 PASS at rtol 1e-12 while `worst_efficiency_lower` matches on all 14 DONE calls.
- Timings are single-threaded local CPU (`AMD Ryzen 7 4800H`) and not comparable to Codex or Colab numbers.
- Command: `.venv\Scripts\python.exe reports/w23-maximin-scale/bench.py` (total wall 1800.07s).
