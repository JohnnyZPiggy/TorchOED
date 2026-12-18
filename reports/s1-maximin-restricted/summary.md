# S1 Maximin Restricted Intermediate Scans (#2126)

- **CPU:** AMD Ryzen 7 4800H with Radeon Graphics
- **OS:** Linux 6.18.58.1-microsoft-standard-WSL2 (x86_64)
- **Python / PyTorch:** 3.13.16 / 2.15.0+cpu (`threads=1`, `float64`)
- **Library SHA:** `691617a7b1451eadf8880793f92e12c145c93609`
- **Total wall:** 924.98 s
- **S1-M1 SHA-256:** `83e6361c4249ffa7c9870813719a15302fe0137ca95003d6053e4870c3017044`
- **S1-M2 SHA-256:** `4ffe9df139e71db1f88964c497a3adb276ff10f35e91b9f3e9ca1f436e15b635`
- **Note:** host-local inputs (AMD AVX2 `torch.exp` 1-ULP difference from the frozen Linux x86-64 hashes); all configurations use the same bytes; no absolute comparison with #2097/#2112

## `benchmarks/s1/cases.py --check`
```text
S1-A1 shape=(10000, 10) seed=261001 sha256=3f8427585f3a41fd433d55c66dc1550b24b8ff3dd7dee37374948c1d3532f7b5 [OK]
S1-A2 shape=(100000, 10) seed=261002 sha256=d882789e90b2153a44a68b5d36a4c666009366ed46721a433419a221d3a067c9 [OK]
S1-A3 shape=(1000000, 10) seed=261003 sha256=c0f1d58a3f256ed85c3c0ae05ad0f9f080a67e67493a91c3269506b451ad14a3 [OK]
S1-M1 shape=(60, 100001, 2) seed=None sha256=83e6361c4249ffa7c9870813719a15302fe0137ca95003d6053e4870c3017044 [MISMATCH]
S1-M2 shape=(60, 1000001, 2) seed=None sha256=4ffe9df139e71db1f88964c497a3adb276ff10f35e91b9f3e9ca1f436e15b635 [MISMATCH]
/home/zhangru/venv-s1-cpu/lib/python3.13/site-packages/torch/_subclasses/functional_tensor.py:377: UserWarning: Failed to initialize NumPy: No module named 'numpy' (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:82.)
  cpu = _conversion_method_template(device=torch.device("cpu"))
ERROR: S1-M1 expected fac1da0b640bf8e42ba7ed41dc3a9e0dff9f775a909a413f493747205b387a6f, got 83e6361c4249ffa7c9870813719a15302fe0137ca95003d6053e4870c3017044
ERROR: S1-M2 expected ac8c18711be6607188b509b2845d95a3a196d9f685f8009b4a4210ee3d7166f6, got 4ffe9df139e71db1f88964c497a3adb276ff10f35e91b9f3e9ca1f436e15b635
```

## Results

| Case | Crit | Config | Wall (s) | Ratio vs main | Rounds | Full scans | Eval (s) | `ratio_bound` | Reason | PASS | Fresh cert diff |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| S1-M1 | D | main | 4.30 | 1.000× | 3 | 3 | 1.77 | 0.99999973 | certified | PASS | — |
| S1-M1 | D | restricted c=0.9 | 4.32 | 1.006× | 4 | 2 | 1.81 | 0.99999973 | certified | PASS | 0.00e+00 |
| S1-M1 | D | restricted c=0.5 | 4.89 | 1.138× | 4 | 2 | 2.33 | 0.99999973 | certified | PASS | 0.00e+00 |
| S1-M1 | A | main | 9.92 | 1.000× | 2 | 2 | 1.34 | 0.99999989 | certified | PASS | — |
| S1-M1 | A | restricted c=0.9 | 10.44 | 1.052× | 3 | 2 | 1.65 | 0.99999989 | certified | PASS | 0.00e+00 |
| S1-M1 | A | restricted c=0.5 | 11.31 | 1.139× | 3 | 2 | 1.92 | 0.99999989 | certified | PASS | 0.00e+00 |
| S1-M2 | D | main | 47.48 | 1.000× | 4 | 4 | 27.15 | 0.99999974 | certified | PASS | — |
| S1-M2 | D | restricted c=0.9 | 54.58 | 1.150× | 5 | 2 | 32.29 | 0.99999974 | certified | PASS | 0.00e+00 |
| S1-M2 | D | restricted c=0.5 | 76.52 | 1.612× | 5 | 2 | 51.97 | 0.99999974 | certified | PASS | 0.00e+00 |
| S1-M2 | A | main | 121.03 | 1.000× | 3 | 3 | 24.73 | 0.99999939 | certified | PASS | — |
| S1-M2 | A | restricted c=0.9 | 122.51 | 1.012× | 4 | 2 | 25.51 | 0.99999939 | certified | PASS | 0.00e+00 |
| S1-M2 | A | restricted c=0.5 | 135.39 | 1.119× | 4 | 2 | 39.31 | 0.99999939 | certified | PASS | 0.00e+00 |

## Per-round tables (S1-M2)

### S1-M2 D — main
| Step | Kind | `len(R)` | Eval (s) | Sub-solve (s) | `ratio_bound` |
|---:|---|---:|---:|---:|---:|
| 1 | full | 1000001 | 6.99 | — | 0.99997581 |
| 2 | full | 1000001 | 7.43 | — | 0.99999461 |
| 3 | full | 1000001 | 6.60 | — | 0.99999870 |
| 4 | full | 1000001 | 6.13 | — | 0.99999974 |

### S1-M2 D — restricted c=0.9
| Step | Kind | `len(R)` | Eval (s) | Sub-solve (s) | `ratio_bound` |
|---:|---|---:|---:|---:|---:|
| 1 | full | 1000001 | 6.05 | 0.33 | 0.99997581 |
| 2 | restricted | 768705 | 6.59 | 0.64 | 0.99999461 |
| 3 | restricted | 768705 | 6.97 | 0.87 | 0.99999870 |
| 4 | restricted | 768705 | 6.34 | 2.85 | 0.99999974 |
| 5 | full | 1000001 | 6.34 | 0.00 | 0.99999974 |

### S1-M2 D — restricted c=0.5
| Step | Kind | `len(R)` | Eval (s) | Sub-solve (s) | `ratio_bound` |
|---:|---|---:|---:|---:|---:|
| 1 | full | 1000001 | 6.52 | 0.31 | 0.99997581 |
| 2 | restricted | 1000001 | 10.50 | 0.68 | 0.99999461 |
| 3 | restricted | 1000001 | 15.01 | 0.97 | 0.99999870 |
| 4 | restricted | 1000001 | 12.64 | 2.97 | 0.99999974 |
| 5 | full | 1000001 | 7.30 | 0.00 | 0.99999974 |

### S1-M2 A — main
| Step | Kind | `len(R)` | Eval (s) | Sub-solve (s) | `ratio_bound` |
|---:|---|---:|---:|---:|---:|
| 1 | full | 1000001 | 7.85 | — | 0.99998500 |
| 2 | full | 1000001 | 8.64 | — | 0.99999668 |
| 3 | full | 1000001 | 8.24 | — | 0.99999939 |

### S1-M2 A — restricted c=0.9
| Step | Kind | `len(R)` | Eval (s) | Sub-solve (s) | `ratio_bound` |
|---:|---|---:|---:|---:|---:|
| 1 | full | 1000001 | 7.18 | 1.96 | 0.99998500 |
| 2 | restricted | 598245 | 5.46 | 1.35 | 0.99999668 |
| 3 | restricted | 598245 | 4.41 | 8.55 | 0.99999939 |
| 4 | full | 1000001 | 8.45 | 0.00 | 0.99999939 |

### S1-M2 A — restricted c=0.5
| Step | Kind | `len(R)` | Eval (s) | Sub-solve (s) | `ratio_bound` |
|---:|---|---:|---:|---:|---:|
| 1 | full | 1000001 | 6.61 | 2.02 | 0.99998500 |
| 2 | restricted | 959858 | 8.32 | 1.35 | 0.99999668 |
| 3 | restricted | 959858 | 13.78 | 8.09 | 0.99999939 |
| 4 | full | 1000001 | 10.60 | 0.00 | 0.99999939 |

## Predictions
- **P1** (some `c` gives S1-M2 D wall ≤ 0.8× `main`, certified): **MISS**
- **P2** (the same `c` gives S1-M2 A wall ≤ 0.9× `main`, certified): **MISS**
- **P3** (no prototype row needs more than 2 full scans): **HIT**

## Where the remaining time goes
On S1-M2 D, `main` spends 27.15 s of 47.48 s in `_maximin_evaluate` scans; restricted scans increase evaluation time to 32.29 s (`c=0.9`, `len(R)=768705`) and 51.97 s (`c=0.5`, `len(R)=1000001`) because fancy-indexing `F[:, R]` copies most of `F` and an extra full verification scan is needed at convergence. On S1-M2 A, `main` spends 24.73 s of 121.03 s in scans, so local-optimum solves (~85 s) dominate wall time regardless of `c`.
