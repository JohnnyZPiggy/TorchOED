# W21-G2/G3 Fixed A/I Rank-Update CPU Trial (Issue #803)

- **Status:** PASS (10/10 invocations, 20/20 A/I cases, `rtol=atol=1e-10` vs fresh dense calculation)
- **Source SHA:** `94e8fe62aedb22ebd56a418c423eb7e948ef6c35` (`tools/bench_ai_rank_update.py` commit `d4942313dfaf41f7249bcc0e53131a6589279900`)
- **Environment:** AMD Ryzen 7 4800H with Radeon Graphics, Python `3.14.6`, PyTorch `2.15.0+cpu`, 1 thread (`torch.set_num_threads(1)`, `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=1`)
- **Runtime:** `52.219 s` total wall time (budget `1500 s`, no timeout/error); CPU load before/after invocations `0.00%–11.32%` (median `1.80%`)
- **Protocol:** `m in {10000, 100000}`, `seeds 0..4` in order, 2 warm-ups + 5 alternating timing pairs per method; raw outputs in `results.json` and per-invocation load/wall telemetry in `runtime.json`

## Numerical Discrepancies (Recurrence vs Fresh Dense, all 20 cases)

| Quantity | Max absolute error | Max relative norm error |
| --- | ---: | ---: |
| `H` | `1.599e-14` | `1.411e-15` |
| `R` | `2.220e-14` | `2.459e-15` |
| `s` | `1.023e-12` | `2.240e-15` |
| `tau` | `4.263e-14` | `5.723e-16` |
| `beta` | `1.943e-16` | `1.191e-15` |

## Same-Host Timing Distributions (`old / new` median ratio across 5 seeds)

| `m` | Criterion | Ratio min | Ratio median | Ratio max | Dense median (ms) | Update median (ms) | Init median (ms, separate) |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | A | `1.4910` | `1.5446` | `1.6404` | `1.499` | `0.965` | `3.208` |
| 10,000 | I | `1.4644` | `1.5628` | `1.6018` | `1.534` | `0.995` | `2.277` |
| 100,000 | A | `1.7080` | `1.7954` | `1.8323` | `23.816` | `13.401` | `30.453` |
| 100,000 | I | `1.7604` | `1.7723` | `1.8931` | `23.530` | `13.273` | `32.431` |

## Scope & Next Suggested Experiment

- All timings are within this single AMD Ryzen 7 4800H CPU environment and are not combined with Codex, Colab, or historical hosts. Initialization is timed separately from the pair move.
- This single-transfer trial establishes neither long-trajectory numerical stability nor end-to-end solver speedup; production adoption remains an Architect decision.
- **Suggested next change to try:** benchmark a multi-step trajectory (e.g. 50–200 consecutive pair transfers) tracking accumulated drift and testing whether in-place updates on `R` and `s` (`addr_`/in-place vector ops) avoid temporary `(m, p)` allocations that currently dominate the `O(mp)` step at `m = 10^5`.
