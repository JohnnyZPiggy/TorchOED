# Issue #2149: S1-M1/M2 D/A Lazy Certificate Scan (§306) on CUDA

## Environment & Accounting
- **Library under test:** PR #2152 (`feat/2144-maximin-lazy-306`) head `c541066d03d087fee0293e73e01ff5d618eb140e`
- **GPU:** Tesla T4 (`15360 MiB`), NVIDIA driver `580.82.07`
- **Software:** Python `3.13.18`, PyTorch `2.14.1+cu130`, CUDA `13.0`, `Linux-6.6.159+-x86_64-with-glibc2.39`
- **Compute Units:** `0.62 CU` used for this task (balance `151.54 -> 150.92 CU`; December total ≈ `150.3 CU` of 200)
- **Artifact integrity:** `results.json` SHA-256 = `3119cd7361ce903d7ab845170e7fb372456dd55c3125e00302ff7a3c5edcfdf0`

## Step 0 & Step 1 Checks
- `python3 benchmarks/s1/cases.py --check`: **PASS** (`Verified 5 frozen S1 inputs.`, 7.943 s)
- `pytest -q tests/test_maximin_lazy_306.py tests/test_maximin_screen_299.py tests/test_maximin_screen_a_302.py`: **PASS** (`14 passed in 31.91s`)

## Step 2: CUDA `screen=False` vs `screen=True` (§306 Lazy Scan)

All 8 cells certified (`reason="certified"`). One warm-up call per CUDA configuration (untimed), then one timed call with `torch.cuda.synchronize()`.

| Case | Crit | `screen` | CUDA wall (s) | Speedup | Rounds | Per-round exact evals (CUDA) | `ratio_bound` (CUDA) | CPU wall (s) | `\|Δ ratio_bound\|` (CUDA vs CPU) |
|---|---|---|---:|---:|---:|---|---:|---:|---:|
| S1-M1 | D | `False` | 4.4733 | 1.000× | — | full (`100001`/round) | `0.999999869184` | 5.6829 | `6.25e-08` |
| S1-M1 | D | `True` | 4.1273 | **1.084×** | 3 | `[100001, 15816, 14113]` | `0.999999869184` | 5.0610 | `6.25e-08` |
| S1-M1 | A | `False` | 16.8671 | 1.000× | — | full (`100001`/round) | `0.999999945568` | 12.1796 | `6.52e-08` |
| S1-M1 | A | `True` | 16.8495 | **1.001×** | 2 | `[100001, 3413]` | `0.999999945568` | 11.6670 | `6.52e-08` |
| S1-M2 | D | `False` | 18.3790 | 1.000× | — | full (`1000001`/round) | `0.999999711891` | 44.0220 | `1.10e-08` |
| S1-M2 | D | `True` | 13.4954 | **1.362×** | 4 | `[1000001, 130404, 160432, 146437]` | `0.999999711891` | 30.7701 | `1.10e-08` |
| S1-M2 | A | `False` | 86.6348 | 1.000× | — | full (`1000001`/round) | `0.999999529579` | 131.0763 | `4.15e-07` |
| S1-M2 | A | `True` | 81.0209 | **1.069×** | 3 | `[1000001, 63563, 40247]` | `0.999999529579` | 120.5240 | `4.15e-07` |

## Findings & Next Change to Try
- **Exact certificate agreement:** On CUDA, `screen=True` matches `screen=False` to `<= 2.3e-15` in `ratio_bound` across all 4 `(case, criterion)` pairs, with identical `iterations` (`63, 56, 121, 172`). CUDA vs CPU `ratio_bound` agrees within `<= 4.15e-07` (both certified at `1 - 1e-6`).
- **Lazy scan reduction:** On S1-M2, §306 cuts exact evaluations after round 1 to `13%–16%` for D (`[1000001, 130404, 160432, 146437]`) and `4%–6.4%` for A (`[1000001, 63563, 40247]`). This yields **1.362×** end-to-end speedup on S1-M2 D (`18.38 s -> 13.50 s`) and **1.069×** on S1-M2 A (`86.63 s -> 81.02 s`).
- **Next change to try:** On A-optimality, `_maximin_locals` (solving K=60 independent local A-optimal designs) dominates total wall time, capping the end-to-end gain of the lazy certificate scan at `1.069×` despite cutting post-round-1 scan work by `~95%`. Batching or accelerating `_maximin_locals` on CUDA (parallelizing across the K scenarios instead of looping over K) is the primary remaining bottleneck for S1-M2 A.
