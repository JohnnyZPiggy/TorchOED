# P11 certified float32 sensitivities

AMD Ryzen 7 4800H with Radeon Graphics, one Torch thread, Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39, Python 3.12.3, Torch 2.15.0+cpu, main `64f022fd8d73261da7f529eefa79ded61d1230be`.

Run `PYTHONPATH=src python reports/p11-f32-apriori/run.py` from the repository root on Linux. Candidates come from the frozen recipes. Information uses uniform weights as specified for this report. Timings are CPU wall-clock medians of three calls after one warm-up, with no synchronization. Memory is the process peak RSS increase after constructing the input. Screening and the error ratios are measured on the certified row.

| Case | Shape | Method | Seconds | Peak increase MiB | Max ratio | Median ratio | Float64 / certified screened | Efficiency lower | K, e, h, C |
|---|---|---|---:|---:|---:|---:|---|---:|---|
| C5 | 10000 × 10 | float64 | 0.00547362 | 4.34375 | — | — | — | — | — |
| C5 | 10000 × 10 | residual | 0.0285956 | 16.1406 | 0.387407 | 0.0710921 | 10 / 10 | 0.303666641 | — |
| C5 | 10000 × 10 | apriori | 0.00337574 | 7.96875 | 0.0329298 | 0.00547167 | 10 / 10 | 0.30366387 | 3.16511, 4.52773e-06, 1.22343e-14, 9.71115e-06 |
| C6 | 1000000 × 10 | float64 | 0.575772 | 158.207 | — | — | — | — | — |
| C6 | 1000000 × 10 | residual | 3.7774 | 114.312 | 0.479989 | 0.0709763 | 420 / 420 | 0.209010768 | — |
| C6 | 1000000 × 10 | apriori | 0.404442 | 53.7539 | 0.0438767 | 0.00540891 | 420 / 420 | 0.209008867 | 3.16231, 4.52372e-06, 1.22127e-14, 9.70313e-06 |
| C7 | 1000000 × 50 | float64 | 5.16184 | 769.059 | — | — | — | — | — |
| C7 | 1000000 × 50 | residual | 13.932 | 421.863 | 0.0901585 | 0.0126203 | 0 / 0 | 0.433431339 | — |
| C7 | 1000000 × 50 | apriori | 1.61656 | 94.6094 | 0.00313469 | 0.000437315 | 0 / 0 | 0.433393349 | 7.07144, 4.38353e-05, 2.83137e-13, 9.07126e-05 |

The float64/a-priori wall ratios were 1.62×, 1.42×, 3.19× for C5–C7.

The residual/a-priori wall ratios were 8.47×, 9.34×, 8.62× for C5–C7.

Total wall time: 257.21 s.
