# P16 W95: §320 Betting Doubling Rule on P16-C2 and P16-C3 (#2257)

- **Library SHA:** `674f4126322ebd08e8113b7004a1ee11c614fdd6`
- **Host CPU:** AMD Ryzen 7 4800H with Radeon Graphics
- **Platform / Python / Torch:** Windows-11-10.0.26300-SP0 · Python 3.14.6 · torch `2.15.0+cpu`
- **Workers:** 8 (`torch.set_num_threads(1)` per worker)
- **Total wall time (elapsed at stop):** 1975.0 s (cap: 1800 s)
- **Summed CPU seconds (14 completed worker runs):** 5759.10 s
- **Parameters:** `draws=400`, `alpha=0.05`, `step=5`, `cs="betting"`, cap `400*2^6`, seeds `0..4`, CRN `7_000_000 + seed`.
- **Bernstein reference:** not re-run; see #2251 (`reports/p16-mass-certificate-betting/`) for D = 400.
- **Provenance note:** `results.json` and `summary.md` were assembled from worker stdout after a manual stop (see `assemble_from_stdout` in `run.py`).
- **Time cap note:** The 1800 s cap was exceeded by 175 s: the `ε = 0.02` batch started before the cap and was killed by hand at 1975.0 s wall. All 10 `ε = 0.05` runs finished (`k = 5` per case). Under `ε = 0.02`, 4/5 P16-C2 seeds finished; P16-C2 seed 4 and P16-C3 seeds 0–4 were marked `NOT_RUN`.

## Per-case summary

| Case | ε | Status | k | Certified | Median `draws_used` | Max `draws_used` | Median `regret_bound` | Max `regret_bound` | Sum wall (s) | Sum CPU (s) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P16-C2 | 0.05 | RUN | 5 | 5/5 | 800 | 800 | 0.034022 | 0.039164 | 1377.36 | 1364.91 |
| P16-C2 | 0.02 | PARTIAL_NOT_RUN_CAP | 4 | 4/4 | 1600 | 1600 | 0.017928 | 0.018577 | 3252.00 | 3070.17 |
| P16-C3 | 0.05 | RUN | 5 | 5/5 | 800 | 1600 | 0.039636 | 0.049042 | 1336.91 | 1324.02 |
| P16-C3 | 0.02 | NOT_RUN | 0 | — | — | — | — | — | — | — |

## Pre-registered predictions

- **C1':** **HIT** — at eps=0.05, >= 4 of 5 seeds are certified in each of C2 and C3 (P16-C2=True, P16-C3=True).
- **C2':** **HIT** — at eps=0.05, median draws_used <= 1600 in both C2 and C3 (P16-C2=True, P16-C3=True).
- **NOT_RUN (30-min wall cap):** `P16-C2 seed=4 eps=0.02`, `P16-C3 seeds=0..4 eps=0.02`.

## Per-seed results (14 completed runs)

| Case | Seed | ε | Certified | `draws_used` | `regret_bound` | Wall (s) | CPU (s) |
|---|---:|---:|---|---:|---:|---:|---:|
| P16-C2 | 0 | 0.02 | True | 1600 | 0.015604 | 812.11 | 765.05 |
| P16-C2 | 1 | 0.02 | True | 1600 | 0.018455 | 818.86 | 773.31 |
| P16-C2 | 2 | 0.02 | True | 1600 | 0.017401 | 802.56 | 758.39 |
| P16-C2 | 3 | 0.02 | True | 1600 | 0.018577 | 818.47 | 773.42 |
| P16-C2 | 0 | 0.05 | True | 800 | 0.032493 | 275.34 | 272.66 |
| P16-C2 | 1 | 0.05 | True | 800 | 0.033758 | 277.15 | 275.19 |
| P16-C2 | 2 | 0.05 | True | 800 | 0.034022 | 275.69 | 272.92 |
| P16-C2 | 3 | 0.05 | True | 800 | 0.036571 | 273.85 | 271.39 |
| P16-C2 | 4 | 0.05 | True | 800 | 0.039164 | 275.33 | 272.75 |
| P16-C3 | 0 | 0.05 | True | 1600 | 0.035432 | 450.77 | 446.36 |
| P16-C3 | 1 | 0.05 | True | 800 | 0.037921 | 296.12 | 293.28 |
| P16-C3 | 2 | 0.05 | True | 800 | 0.049042 | 298.17 | 294.73 |
| P16-C3 | 3 | 0.05 | True | 800 | 0.039636 | 146.42 | 145.42 |
| P16-C3 | 4 | 0.05 | True | 800 | 0.043495 | 145.43 | 144.23 |
