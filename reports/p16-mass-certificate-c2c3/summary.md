# P16 W95: §320 Betting Doubling Rule on P16-C2 and P16-C3 (#2257)

- **Library SHA:** `dae1c22778235f9bc44a45944ceb4892dcf6981b`
- **Host CPU:** AMD Ryzen 7 4800H with Radeon Graphics
- **Platform / Python / Torch:** Windows-11-10.0.26300-SP0 · Python 3.14.6 · torch `2.15.0+cpu`
- **Workers:** 8 (`torch.set_num_threads(1)` per worker)
- **Wall time (`eps=0.05`):** 975.30 s (`eps=0.02` cancelled ~413 s in with 0 seeds finished to stay within the 30 min / 1800 s wall cap)
- **Summed CPU seconds (`eps=0.05`, workers):** 5198.93 s
- **Parameters:** `draws=400`, `alpha=0.05`, `step=5`, `cs="betting"`, cap `400*2^6`, seeds `0..4`, CRN `7_000_000 + seed`.
- **Bernstein reference:** not re-run; see #2251 (`reports/p16-mass-certificate-betting/`) for D = 400.

## Per-case summary

| Case | ε | k | Certified | Median `draws_used` | Max `draws_used` | Median `regret_bound` | Max `regret_bound` | Sum wall (s) | Sum CPU (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P16-C2 | 0.05 | 5 | 5/5 | 800 | 800 | 0.034022 | 0.039164 | 2700.38 | 2472.40 |
| P16-C2 | 0.02 | 0 | NOT_RUN | — | — | — | — | — | — |
| P16-C3 | 0.05 | 5 | 5/5 | 800 | 1600 | 0.039636 | 0.049042 | 2893.56 | 2726.53 |
| P16-C3 | 0.02 | 0 | NOT_RUN | — | — | — | — | — | — |

## Pre-registered predictions

- **C1':** **HIT** — at eps=0.05, >= 4 of 5 seeds are certified in each of C2 and C3 (P16-C2=5/5, P16-C3=5/5).
- **C2':** **HIT** — at eps=0.05, median draws_used <= 1600 in both C2 and C3 (P16-C2=800, P16-C3=800).
- **NOT_RUN epsilons (time cap):** `[0.02]` (`k=0` each for P16-C2 and P16-C3).

## Per-seed results (`eps=0.05`)

| Case | Seed | ε | Certified | `draws_used` | `regret_bound` | Wall (s) | CPU (s) |
|---|---:|---:|---|---:|---:|---:|---:|
| P16-C2 | 0 | 0.05 | True | 800 | 0.032493 | 536.06 | 494.38 |
| P16-C2 | 1 | 0.05 | True | 800 | 0.033758 | 538.13 | 492.77 |
| P16-C2 | 2 | 0.05 | True | 800 | 0.034022 | 543.64 | 496.81 |
| P16-C2 | 3 | 0.05 | True | 800 | 0.036571 | 545.80 | 497.08 |
| P16-C2 | 4 | 0.05 | True | 800 | 0.039164 | 536.75 | 491.36 |
| P16-C3 | 0 | 0.05 | True | 1600 | 0.035432 | 975.30 | 918.53 |
| P16-C3 | 1 | 0.05 | True | 800 | 0.037921 | 599.26 | 551.39 |
| P16-C3 | 2 | 0.05 | True | 800 | 0.049042 | 604.18 | 550.47 |
| P16-C3 | 3 | 0.05 | True | 800 | 0.039636 | 357.10 | 352.50 |
| P16-C3 | 4 | 0.05 | True | 800 | 0.043495 | 357.72 | 353.64 |
