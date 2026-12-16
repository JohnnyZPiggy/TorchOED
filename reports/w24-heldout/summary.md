# Week 24 Frozen Held-Out H66–H68 (#1298)

- **Library SHA:** `8bc8c52464dc79fefc8072f718b7de43f73fa738` · **Verdict:** **2/3 MATCH** (run once, as-is, no tuning)
- **Command:** `python reports/w24-heldout/run.py` (`77.75 s`, 1 thread, AMD Ryzen 7 4800H, Python `3.14.6`, PyTorch `2.15.0+cpu`)

| Case | API (defaults) | Metric | Threshold | Verdict | Certificate | Iterations | Reason | Sum(w) | Min(w) | Seconds |
|---|---|---:|---:|---|---:|---:|---|---:|---:|---:|
| H66 | `e_optimal_design(F, method="adaptive")` | `0.9999483793` | `>= 0.999` | **MATCH** | `0.9999000033` | 13 705 | `tol` | `1.000000` | `0.0` | `16.55` |
| H67 | `kiefer_design(F, -0.5)` | `0.9999966645` | `>= 0.999999` | **NO_MATCH** | `0.9999925009` | 100 000 | `max_iter` | `1.000000` | `5e-324` | `35.63` |
| H68 | `maximin_design(F, "D")` | `0.9999998757` | `>= 0.999999` | **MATCH** | `0.9999990254` | 3 867 | `certified` | `1.000000` | `0.044937` | `25.44` |

- **Notes:** H66 used merged `method="adaptive"` (§183); H67 used merged `kiefer_design(F, -0.5)` (default `method="multiplicative"`) and stopped at `max_iter=100000` (`3.3e-6` short of `1`, `2.3e-6` short of the `1e-6` threshold); H68 certified at defaults. All metrics recomputed from returned weights via dense float64 `torch.linalg.eigvalsh` / `slogdet`.
