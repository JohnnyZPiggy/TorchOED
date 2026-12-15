# P11 frozen CPU operator benchmarks

AMD Ryzen 7 4800H with Radeon Graphics, 16 logical CPUs, 8 Torch threads. Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39, Python 3.12.3, Torch 2.15.0+cpu, main `aff5c0501fb4921bc97e13e9b51f266c7494ab0a`.

From the checkout on Linux run `PYTHONPATH=src python reports/p11-operator-bench-cpu/bench.py`.

Input bytes are verified before timing each case, with one thread for the frozen recipes. Wall times are CPU measurements without synchronization. Each operator was warmed up once and measured five times. Peak memory is the isolated process peak RSS increase above the post-input baseline, including accuracy references.

| ID | Operator | Shape | Accuracy | Max error | Median s | Min s | Peak increase MiB |
|---|---|---|---|---:|---:|---:|---:|
| P11-C1 | weighted Gram | F: 10000×10 float64, w: 10000 float64 | PASS | 0 | 0.000516827 | 0.00047099 | 9.25 |
| P11-C2 | weighted Gram | F: 1000000×10 float64, w: 1000000 float64 | PASS | 0 | 0.197845 | 0.173261 | 315.48 |
| P11-C3 | weighted Gram | F: 1000000×50 float64, w: 1000000 float64 | PASS | 0 | 0.872627 | 0.758486 | 1536.5 |
| P11-C4 | weighted Gram | F: 10000000×10 float64, w: 10000000 float64 | PASS | 0 | 2.08777 | 1.9941 | 3066.32 |
| P11-C5 | sensitivities and maximum | F: 10000×10 float64, M: 10×10 float64 | PASS | 1.06581e-14 | 0.0010974 | 0.000637665 | 9.18359 |
| P11-C6 | sensitivities and maximum | F: 1000000×10 float64, M: 10×10 float64 | PASS | 2.13163e-14 | 0.112196 | 0.10251 | 166.434 |
| P11-C7 | sensitivities and maximum | F: 1000000×50 float64, M: 50×50 float64 | PASS | 4.9738e-14 | 0.506252 | 0.449064 | 785.543 |
| P11-C8 | sensitivities and maximum | F: 10000000×10 float64, M: 10×10 float64 | PASS | 2.13163e-14 | 1.39512 | 1.20723 | 1540.5 |
| P11-C9 | batched Cholesky log determinant | M: 1024×10×10 float64 | PASS | 2.66454e-15 | 0.00101481 | 0.000908983 | 11.8164 |
| P11-C10 | batched Cholesky log determinant | M: 1024×50×50 float64 | PASS | 1.06581e-14 | 0.0311119 | 0.0285053 | 43.9492 |
| P11-C11 | simplex projection | a: 1000000 float64 | PASS | 0 | 0.129915 | 0.125017 | 66.4375 |
| P11-C12 | simplex projection | a: 10000000 float64 | PASS | 0 | 1.88839 | 1.78501 | 470.957 |
| P11-C13 | top-k selection (k=100) | scores: 10000000 float64 | PASS | 0 | 0.298186 | 0.258858 | 231.59 |
| P11-C14 | top-k selection (k=10000) | scores: 10000000 float64 | PASS | 0 | 0.3314 | 0.250597 | 231.398 |
| P11-C15 | rank-one D inverse update | M: 10×10 float64, rows: 10000×10 float64, alpha: 10000 float64 | PASS | 4.28285e-15 | 2.05845 | 1.54138 | 61.7031 |
| P11-C16 | rank-one D inverse update | M: 50×50 float64, rows: 10000×50 float64, alpha: 10000 float64 | PASS | 4.67211e-15 | 3.67684 | 3.17686 | 1162.07 |

## Float32 Gram versus float64

| ID | Float32 median s | Float32 min s | Float64/Float32 median ratio | §246 bound satisfied |
|---|---:|---:|---:|---|
| P11-C1 | 0.00166369 | 0.00146248 | 0.310651 | yes |
| P11-C2 | 0.0705838 | 0.0649813 | 2.80298 | yes |
| P11-C3 | 0.193435 | 0.159395 | 4.51122 | yes |
| P11-C4 | 0.812377 | 0.7138 | 2.56995 | yes |

The §246 column compares against the float64 lift of the rounded float32 inputs. C15–C16 call the shared `_d_rank_update` with a zero donor row to isolate the positive rank-one update. The current exact-exchange module scores swaps using triangular factors.

Total controller time: 278.355 s.
