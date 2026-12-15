# P11 certified float32 sensitivities

AMD Ryzen 7 4800H with Radeon Graphics, one Torch thread, Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39, Python 3.12.3, Torch 2.15.0+cpu, main `aff5c0501fb4921bc97e13e9b51f266c7494ab0a`.

Run `PYTHONPATH=src python reports/p11-f32-sensitivities/run.py` from the repository root on Linux. Candidates come from the frozen recipes. Information uses uniform weights as specified for this report. Timings are CPU wall-clock medians of three calls after one warm-up, with no synchronization. Memory is the process peak RSS increase after constructing the input. Screening and the error ratios are measured on the certified row.

| Case | Shape | Method | Seconds | Peak increase MiB | Max ratio | Median ratio | Float64 / certified screened | Efficiency lower |
|---|---|---|---:|---:|---:|---:|---|---:|
| C5 | 10000 × 10 | float64 | 0.00150755 | 4.41797 | — | — | — | — |
| C5 | 10000 × 10 | float32 | 0.000987433 | 4.04297 | — | — | — | — |
| C5 | 10000 × 10 | certified | 0.0131022 | 16.1992 | 0.387407 | 0.0710921 | 10 / 10 | 0.303666641 |
| C6 | 1000000 × 10 | float64 | 0.236161 | 158.168 | — | — | — | — |
| C6 | 1000000 × 10 | float32 | 0.28734 | 11.7969 | — | — | — | — |
| C6 | 1000000 × 10 | certified | 1.82285 | 113.816 | 0.479989 | 0.0709763 | 420 / 420 | 0.209010768 |
| C7 | 1000000 × 50 | float64 | 2.38178 | 769.344 | — | — | — | — |
| C7 | 1000000 × 50 | float32 | 1.12379 | 52.7539 | — | — | — | — |
| C7 | 1000000 × 50 | certified | 15.6662 | 390.746 | 0.0901585 | 0.0126203 | 0 / 0 | 0.433431339 |

The full certified path was slower than the float64 reference on all three cases.
Total wall time: 183.50 s.
