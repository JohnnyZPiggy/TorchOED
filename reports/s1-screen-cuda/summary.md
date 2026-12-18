# S1 Maximin Screening — CUDA Test Verification (#2104)

- **GPU:** Tesla T4 (driver `580.82.07`)
- **Software:** PyTorch `2.14.1+cu130`, CUDA `13.0`, Python `3.13.18`
- **CPU:** `Intel(R) Xeon(R) CPU @ 2.00GHz` (`Linux-6.6.159+-x86_64-with-glibc2.39`)
- **Library SHAs:**
  - `#2114` head (`main` with merged PR #2119): `691617a7b1451eadf8880793f92e12c145c93609`
  - `#2116` head (`feat/2116-maximin-screen-a`, PR #2138): `1df53c4c0ff318273c535e610435d0ef93582227`
- **Compute units:** `< 0.05 CU` for this task (balance `151.54 -> 151.54 CU`, ~2 min at `1.32 CU/hr`; December total `~149.7 CU / 200 CU`)
- **Artifact integrity:** `reports/s1-screen-cuda/results.json` SHA-256 `6f95eb65d5bdf632ecaf546247337a540eca847f496fb44f4a57c856fea661bd` (verified in repo before `colab stop`; `colab usage` confirmed `Active assignments: 0` after stop)

## Step 1 — CUDA Test Results

| Head | Command | Result | Wall (s) | Notes |
|---|---|---|---:|---|
| `#2114` (`691617a7`) | `pytest -q tests/test_maximin_cpu_subsolve.py` | **PASS** (1 passed) | 9.424 | `\|Δ ratio_bound\| = 1.329e-08` (`cpu=0.999999979167816`, `cuda=0.9999999658741497`, both `certified`) |
| `#2116` (`1df53c4c`) | `pytest -q tests/test_maximin_screen_299.py tests/test_maximin_screen_a_302.py tests/test_maximin_float32_scan.py` | **PASS** (15 passed) | 40.432 | All §299, §302, and float32-scan tests pass on Tesla T4 |

## Step 2 — Frozen S1-M1/M2 A Screening Benchmark

**Skipped** per the re-scoped #2104 protocol: the `#2116` handoff reported `screened = 0` on both S1-M1 and S1-M2 for criterion A (vanishing multipliers, §302 (e)), so running the paired CUDA/CPU S1-M1/M2 screening sweep would measure zero screened candidates.

## Verdict

All 16 CUDA and screening tests pass on Tesla T4: `#2114` resolves the red `test_maximin_cpu_subsolve.py` failure with `|Δ ratio_bound| = 1.33e-8 <= 1e-7`, and `#2116` passes all 15 §299/§302/float32-scan tests. Step 2 was skipped because `#2116` screens 0 candidates on S1-M2 for A.

## Next Change to Try

Integrate restricted intermediate scans (`#2126`) or sharper active-set deletion/lazy full-set scanning (`#2133` / `[Math] #2123`, `#2136`) to reduce full-grid scan work at `K = 60` without relying on vanishing per-model multipliers.
