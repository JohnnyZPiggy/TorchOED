# S1-M1 / S1-M2 Maximin I Active-Set Local Solves (#2326)

- **Issue:** #2326
- **Git SHA at run:** `9beccf47793cfb358fc42f9391f40da9cdbf4afd`
- **Host:** `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, PyTorch `2.15.0+cpu`, `torch.set_num_threads(1)`
- **Total script time:** wall `445.68 s`, summed CPU `438.56 s` (budget: ≤ 30 min)
- **`benchmarks/s1/cases.py --check`:** exit `1` (output in `results.json`)
- **Command:** `.venv\Scripts\python.exe reports/s1-maximin-i-active-locals/run.py` (one discarded S1-M1 warm-up before timed runs; same host for base and head).

## Pre-registered Predictions (copied from Issue #2326)

- **P1:** S1-M2 `_maximin_locals` head/base ≤ 0.3.
- **P2:** S1-M2 total wall head/base ≤ 0.5.
- **P3:** `reason == "certified"` on both cases at head, and `ratio_bound_certified` head ≥ base − 1e-9.

### Verdicts

- **P1:** **MISS** — S1-M2 `_maximin_locals` head/base = `0.6854`.
- **P2:** **MISS** — S1-M2 total wall head/base = `0.8743`.
- **P3:** **HIT** — certified on both cases with preserved ratio bounds.

## Same-Host Before / After Results

| Case | Mode | Wall (s) | CPU (s) | `_maximin_locals` (s) | Sub Calls | Full Evals | Cold Fallbacks | Iters | Reason | `ratio_bound_certified` | `worst_efficiency_lower` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `S1-M1` | `base` | 25.46 | 25.31 | 18.54 | 0 | 0 | 0 | 68 | `certified` | `0.999999801942` | `0.617169873728` |
| `S1-M1` | `head` | 13.26 | 13.19 | 9.37 | 151 | 151 | 0 | 31 | `certified` | `0.999999837686` | `0.617169879422` |
| `S1-M2` | `base` | 206.76 | 206.08 | 167.56 | 0 | 0 | 0 | 147 | `certified` | `0.999999224752` | `0.617169836360` |
| `S1-M2` | `head` | 180.77 | 179.80 | 114.85 | 193 | 193 | 0 | 240 | `certified` | `0.999999592236` | `0.617169850717` |

## Active-Set Rounds per Scenario (head)

- **S1-M1:** `[0, 1, 1, 3, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]` (cold fallbacks: `0`)
- **S1-M2:** `[0, 1, 1, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3]` (cold fallbacks: `0`)

## Next change to try

- Extend the active-set local solve pattern to D and A (and run the queued S1-M2 CUDA maximin I follow-up #2327).

## LF SHA-256

- `reports/s1-maximin-i-active-locals/run.py`: `8827e612d2510038371b70f8667f89236a6b2b2fd362e7e68a23558d13bae541`
- `reports/s1-maximin-i-active-locals/results.json`: `c6473c524c435c54bdc557ab10e7a80e441d7a1134afb803ec727b8ef377e09a`
