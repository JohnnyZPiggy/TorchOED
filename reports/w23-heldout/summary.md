# Week 23 frozen held-out run (H63–H65, once, as-is)

- Base SHA: `65d812a9592c4cb89d27b394360945f20cbebf66`
- Host: AMD Ryzen 7 4800H with Radeon Graphics | Python 3.14.6 | torch 2.15.0+cpu | float64 | CPU | total 97.5124 s
- Command: `.venv\Scripts\python.exe reports/w23-heldout/run.py`

| Case | Metric | Verdict | Certificate | Iterations | Reason | Weight sum | Nonneg | Seconds |
|---|---:|---|---:|---:|---|---:|---|---:|
| H63 | 1.0000000000000000 | MATCH | 1.0000000000000000 | 0 | — | 1.0 | true | 0.0330 |
| H64 | 0.9999988139157444 | NO_MATCH | 0.9999666558583772 | 10000 | max_iter | 1.0 | true | 97.2536 |
| H65 | 0.9999999999999561 | MATCH | 0.9999993366091802 | 10 | certified | 1.0 | true | 0.0922 |

Summary: **2/3 MATCH** (threshold `>= 1 - 1e-6`, recomputed from returned weights with dense float64 `torch.linalg.det` / `torch.linalg.inv`).
H63 (`approximate_design(F, "D")`) and H65 (`maximin_design(F, "A")`) matched with default parameters; H64 (`maximin_design(F, "D")`) reached `max_iter = 10000` at metric `0.99999881` (1.19e-6 below 1, certificate `0.999967`) and is recorded as-is with no rerun or tuning.
