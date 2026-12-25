# S1-M1/S1-M2 Maximin I — Seeded, Wider Active-Set Local Solves (#2333)

- **Measured commit (`git_sha`):** `10a5cf5a61626a37d69a19f1011345f0cfe8adcb` (clean tree)
- **Host:** `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD` (Windows, Python `3.14.6`, torch `2.15.0+cpu`, `1` thread)
- **Exact command:** `D:\Dropbox\study\ms-phd\PHD-EPFL\Doctoral proposal\EPFL\small interesting research\TorchOED-AGY\.venv\Scripts\python.exe reports/s1-maximin-i-seeded-locals/run.py`
- **Total runtime:** wall `343.72 s`, summed CPU `335.75 s` (cap: ≤ 1800 s)
- **`benchmarks/s1/cases.py --check`:** exit `1` (expected on Windows AVX2 / torch 2.15.0+cpu per #2097; same-host base-vs-head ratios valid)
- **`run.py` line count:** 114 (budget ≤ 120)

## Pre-registered Predictions (scored as made)

- **P1:** S1-M2 `_maximin_locals` head/base ≤ 0.7 — **MISS** (`0.701492`, 0.701×; missed by 0.001492)
- **P2:** mean rounds per scenario j ≥ 1 on S1-M2 at head ≤ 2.0 — **MISS** (`2.186441`, down from `3.271186`)
- **P3:** `reason == "certified"` on both cases at head, and `ratio_bound_certified` head ≥ base − 1e-9 — **MISS** (both `certified`; S1-M2 diff `+1.78e-07`; S1-M1 diff `-6.16e-08`)
- **P4:** S1-M2 outer iterations at head ≤ base — **HIT** (`62` vs `240`)

## Same-Host Results

| Case | Mode | Wall (s) | CPU (s) | `_maximin_locals` (s) | Mean rounds (j≥1) | Sub-solves | Sub-size min/med/max | Cold fallbacks | Outer iters | Reason | `ratio_bound_certified` | `worst_efficiency_lower` |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---:|
| S1-M1 | base | 13.36 | 13.27 | 9.40 | 2.559 | 151 | 2/66/272 | 0 | 31 | `certified` | 0.999999837686 | 0.617169879422 |
| S1-M1 | head | 11.74 | 11.67 | 6.83 | 1.712 | 101 | 258/259/1040 | 0 | 46 | `certified` | 0.999999776083 | 0.617169858389 |
| S1-M2 | base | 182.29 | 181.56 | 114.98 | 3.271 | 193 | 2/67/272 | 0 | 240 | `certified` | 0.999999592236 | 0.617169850717 |
| S1-M2 | head | 115.56 | 115.20 | 80.66 | 2.186 | 129 | 258/1032/4176 | 0 | 62 | `certified` | 0.999999770715 | 0.617169862605 |

### Ratios (S1-M2 head / base)
- `_maximin_locals`: **`0.701492`** (80.66 / 114.98 s)
- Total wall: **`0.633898`** (115.56 / 182.29 s)
- Sub-solves: 193 → 129 (cold fallbacks: 0 → 0)
- Outer iterations: 240 → 62

## Key Findings

- Seeding `S` before round 1 and expanding by `min(max(3·|S|, 256), m − |S|)` cut S1-M2 sub-solves from 193 to 129 and mean rounds (j ≥ 1) from 3.271 to 2.186, with 0 cold fallbacks.
- S1-M2 total wall time dropped from 182.29 s to 115.56 s (0.634×, −36.6 %), aided by outer iterations dropping from 240 to 62 because the richer seeded local solutions yielded a better initial support.
- `_maximin_locals` missed P1 (≤ 0.7) by 0.0015 (0.701×) because larger sub-solve sizes (max 4 176 vs 272) offset part of the saved full-set certificate/ranking passes.
- S1-M1 remained `certified` (`0.999999776083`, well above `1 − 1e-6`), though `6.16e-8` below base `0.999999837686`, causing P3 to score MISS under the strict `base − 1e-9` check.

## Next change to try

- Keep the `j=0` seed + wider expansion, but cap `S` growth or switch to a smaller initial seed (e.g. `max(2·|S0|, 128)`) combined with reusing the already-computed full-set ranking from round `r` only when `|S|` grows moderately, to avoid paying for 4 176-row sub-solves on early scenarios (j = 3–15).
- Wait for #2327 (CUDA S1-M2 active-set locals) before choosing whether CPU or GPU dominates the next local-solve optimisation.

## LF SHA-256

- `run.py`: `41c5a13db8724b968b89ec15575f5c43510ca06c6de195eaf49d10d05e453f61`
- `results.json`: `73ecba7f77c9c475dde4636f1a51430711fcb14fd35776fead3fd027a1f5551c`
