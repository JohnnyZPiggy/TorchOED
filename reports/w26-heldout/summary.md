# Week 26 Frozen Held-Out H71–H72 (#2182)

- **Library SHA (`git_sha`):** `c7a300a36085ac1f083bd89e98caee161f1a9653` (code equal to `main` `3c7bb616640aa2bd0bcd1f3aaf4950c5e754bf9f`) · **Verdict:** **1/2 MATCH, 1/2 MISMATCH** (run once, as-is, no tuning)
- **Command:** `.venv\Scripts\python.exe reports/w26-heldout/run.py` (wall `3.0393 s`, summed CPU `2.9375 s`, 1 thread, AMD Ryzen 7 4800H `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Windows-11-10.0.26300-SP0, Python `3.14.6`, PyTorch `2.15.0+cpu`)

| Case | API (defaults) | Key returned values | Frozen reference | Threshold | Verdict | Wall (s) | CPU (s) |
|---|---|---|---|---|---|---:|---:|
| H71 | `graph_posterior_rate_allocation(..., weight_draws=2)` | `value = 0.39934531635978915`, `do(0) = 0.9935640801606593`, `se = 0.0` | `F* = 0.4`, `xi = (0, 1, 0)` | `value in [0.399, 0.4+1e-12]` and `do(0) >= 0.95` | **MATCH** | `2.4330` | `2.4219` |
| H72 | `maximin_design(F, "D", method="interior", screen=True)` | `reason = "certified"`, `worst_efficiency_lower = 0.7875511711983819`, `ratio_bound = 0.9999997935510934`, `screened = 0` | `worst_efficiency_lower = 0.787551218136087`, `ratio_bound = 0.9999999932099` | `reason == "certified"`, `worst_efficiency_lower in [0.7875502, 0.7875513]`, `screened >= 1` | **MISMATCH** | `0.4741` | `0.4688` |

- **H71 details:** `weights = [0.006365657007350031, 0.9935640801606593, 7.026283199070391e-05]` (`weight_sum = 1.0`, `min_weight = 7.026283199070391e-05`, `iterations = 2000`, `se = 0.0`). Both conditions pass (`0.399 <= 0.39934531635978915 <= 0.4 + 1e-12` and `0.9935640801606593 >= 0.95`).
- **H72 details:** `reason = "certified"`, `worst_efficiency_lower = 0.7875511711983819` (within `[0.7875502, 0.7875513]`), `ratio_bound = 0.9999997935510934`, `iterations = 80`, `weight_sum = 1.0`, `min_weight = 0.0`, `82` support indices `> 1e-6` (`0`, `4623..4660`, `19957`, `19959..20000`), `screened = 0`. Fails the `screened >= 1` clause (`0 < 1`), reported as-is (`MISMATCH`).
- **Notes:** Both cases were run once with public defaults and only the arguments frozen in `docs/WEEK_GOAL.md` (2026-12-17). `src/` and `tests/` equal `main`.
