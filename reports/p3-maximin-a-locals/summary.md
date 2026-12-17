# P3 Maximin A Local-Solve Method Comparison (#2084)

- **CPU:** AMD Ryzen 7 4800H with Radeon Graphics (threads: 1)
- **Python / PyTorch:** 3.14.6 / 2.15.0+cpu
- **Library SHA:** `bf60bb4e3f00e78cfb88ffbf3e5a5da9ea30369b`
- **Wall time:** 1753.4 s

## Results (all cells)

| m | crit | j | method | seconds | iters | eff_bound | >= 1-1e-9 | supp | rel_diff_vs_pw |
|---:|:---:|---:|:---|---:|---:|---:|:---:|---:|---:|
| 1000001 | A | 0 | pairwise | 0.300 | 1 | 1.000000000000 | yes | 2 | 0.00e+00 |
| 1000001 | A | 0 | away | 0.423 | 1 | 1.000000000000 | yes | 2 | 0.00e+00 |
| 1000001 | A | 0 | multiplicative | CAP | - | - | no | - | - |
| 1000001 | A | 15 | pairwise | 1.680 | 22 | 0.999999999759 | yes | 8 | 0.00e+00 |
| 1000001 | A | 15 | away | CAP | - | - | no | - | - |
| 1000001 | A | 15 | multiplicative | CAP | - | - | no | - | - |
| 1000001 | A | 30 | pairwise | 1.908 | 23 | 0.999999999737 | yes | 6 | 0.00e+00 |
| 1000001 | A | 30 | away | CAP | - | - | no | - | - |
| 1000001 | A | 30 | multiplicative | CAP | - | - | no | - | - |
| 1000001 | A | 45 | pairwise | 1.061 | 14 | 0.999999999735 | yes | 6 | 0.00e+00 |
| 1000001 | A | 45 | away | CAP | - | - | no | - | - |
| 1000001 | A | 45 | multiplicative | CAP | - | - | no | - | - |
| 1000001 | A | 59 | pairwise | 0.986 | 13 | 0.999999999993 | yes | 5 | 0.00e+00 |
| 1000001 | A | 59 | away | CAP | - | - | no | - | - |
| 1000001 | A | 59 | multiplicative | CAP | - | - | no | - | - |
| 1000001 | D | 0 | pairwise | 0.196 | 0 | 1.000000000000 | yes | 2 | 0.00e+00 |
| 1000001 | D | 0 | away | 0.203 | 0 | 1.000000000000 | yes | 2 | 0.00e+00 |
| 1000001 | D | 0 | multiplicative | CAP | - | - | no | - | - |
| 1000001 | D | 15 | pairwise | 0.191 | 0 | 1.000000000000 | yes | 2 | 0.00e+00 |
| 1000001 | D | 15 | away | 0.174 | 0 | 1.000000000000 | yes | 2 | 0.00e+00 |
| 1000001 | D | 15 | multiplicative | CAP | - | - | no | - | - |
| 1000001 | D | 30 | pairwise | 0.185 | 0 | 1.000000000000 | yes | 2 | 0.00e+00 |
| 1000001 | D | 30 | away | 0.182 | 0 | 1.000000000000 | yes | 2 | 0.00e+00 |
| 1000001 | D | 30 | multiplicative | CAP | - | - | no | - | - |
| 1000001 | D | 45 | pairwise | 0.186 | 0 | 1.000000000000 | yes | 2 | 0.00e+00 |
| 1000001 | D | 45 | away | 0.230 | 0 | 1.000000000000 | yes | 2 | 0.00e+00 |
| 1000001 | D | 45 | multiplicative | CAP | - | - | no | - | - |
| 1000001 | D | 59 | pairwise | 0.174 | 0 | 1.000000000000 | yes | 2 | 0.00e+00 |
| 1000001 | D | 59 | away | 0.182 | 0 | 1.000000000000 | yes | 2 | 0.00e+00 |
| 1000001 | D | 59 | multiplicative | CAP | - | - | no | - | - |
| 100001 | A | 0 | pairwise | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 100001 | A | 0 | away | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 100001 | A | 0 | multiplicative | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 100001 | A | 15 | pairwise | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 100001 | A | 15 | away | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 100001 | A | 15 | multiplicative | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 100001 | A | 30 | pairwise | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 100001 | A | 30 | away | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 100001 | A | 30 | multiplicative | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 100001 | A | 45 | pairwise | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 100001 | A | 45 | away | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 100001 | A | 45 | multiplicative | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 100001 | A | 59 | pairwise | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 100001 | A | 59 | away | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 100001 | A | 59 | multiplicative | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 1000001 | A | 0 | mirror | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 1000001 | A | 0 | pdhg | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 1000001 | A | 15 | mirror | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 1000001 | A | 15 | pdhg | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 1000001 | A | 30 | mirror | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 1000001 | A | 30 | pdhg | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 1000001 | A | 45 | mirror | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 1000001 | A | 45 | pdhg | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 1000001 | A | 59 | mirror | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 1000001 | A | 59 | pdhg | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 1000001 | D | 0 | mirror | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 1000001 | D | 0 | pdhg | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 1000001 | D | 15 | mirror | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 1000001 | D | 15 | pdhg | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 1000001 | D | 30 | mirror | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 1000001 | D | 30 | pdhg | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 1000001 | D | 45 | mirror | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 1000001 | D | 45 | pdhg | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 1000001 | D | 59 | mirror | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 1000001 | D | 59 | pdhg | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 100001 | A | 0 | mirror | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 100001 | A | 0 | pdhg | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 100001 | A | 15 | mirror | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 100001 | A | 15 | pdhg | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 100001 | A | 30 | mirror | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 100001 | A | 30 | pdhg | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 100001 | A | 45 | mirror | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 100001 | A | 45 | pdhg | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 100001 | A | 59 | mirror | DROPPED_TOTAL_CAP | - | - | no | - | - |
| 100001 | A | 59 | pdhg | DROPPED_TOTAL_CAP | - | - | no | - | - |

## A Totals at m = 1 000 001 (5 scenarios)

| method | all_A_certified | total_s_1M | ratio_vs_pairwise |
|:---|:---:|---:|---:|
| pairwise | yes (5/5 at 1M) | 5.935 | 1.000x |
| away | no (1/5 at 1M) | CAP | - |
| multiplicative | no (0/5 at 1M) | CAP | - |
| mirror | dropped (total cap) | DROPPED | - |
| pdhg | dropped (total cap) | DROPPED | - |

## Summary

At `m = 1 000 001`, `pairwise` is the only method that reached `efficiency_bound >= 1 - 1e-9` on all 5 A scenarios (5.935 s total, 1–23 iterations each), while `away` hit the 120 s per-call cap on 4/5 A scenarios (`j = 15, 30, 45, 59`) and `multiplicative` hit the 120 s cap on all 5/5 A and 5/5 D scenarios. On reference D at `m = 1 000 001`, `pairwise` (0.931 s) and `away` (0.971 s) both certified all 5 scenarios in 0 iterations. The remaining cells (`m = 100 001` A and `mirror`/`pdhg`) were dropped at the 28-minute total wall cap (`DROPPED_TOTAL_CAP`). No method is faster than `pairwise` at equal certificate (`efficiency_bound >= 1 - 1e-9`).
