# #1268 `e_optimal_design` same-host CPU vs CUDA to N=10^6 (§177): PASS (12/12)
Library `65d812a9` | driver `5d8c44ae` (blob `1eff7562`) | GPU: NVIDIA L4 (23034 MiB), cap `[8, 9]`, driver `580.82.07`
Python 3.13.16 | torch 2.14.1+cu130 | CUDA 13.0 | CPU: Intel(R) Xeon(R) CPU @ 2.20GHz, 12 threads | float64, `tol=0.0`, `max_iter=1000`

| model | N | device | status | seconds | ms/iter | value | upper | efficiency_bound | peak GPU MB | oracle |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| Q | 10001 | cuda | PASS | 3.177 | 3.177 | 0.195776 | 0.247150 | 0.792134 | 9.63 | PASS |
| Q | 10001 | cpu | PASS | 3.913 | 3.913 | 0.195776 | 0.247150 | 0.792134 | — | PASS |
| Q | 100001 | cuda | PASS | 4.294 | 4.294 | 0.177276 | 0.336537 | 0.526765 | 18.97 | PASS |
| Q | 100001 | cpu | PASS | 26.505 | 26.505 | 0.177276 | 0.336537 | 0.526765 | — | PASS |
| Q | 1000001 | cuda | PASS | 28.586 | 28.586 | 0.100387 | 0.506245 | 0.198297 | 113.69 | PASS |
| Q | 1000001 | cpu | PASS | 264.276 | 264.276 | 0.100387 | 0.506245 | 0.198297 | — | PASS |
| R | 10000 | cuda | PASS | 3.177 | 3.177 | 2.675593 | 2.765192 | 0.967598 | 11.25 | — |
| R | 10000 | cpu | PASS | 3.993 | 3.993 | 2.675593 | 2.765192 | 0.967598 | — | — |
| R | 100000 | cuda | PASS | 5.055 | 5.055 | 3.133323 | 3.402693 | 0.920836 | 35.73 | — |
| R | 100000 | cpu | PASS | 31.858 | 31.858 | 3.133323 | 3.402693 | 0.920836 | — | — |
| R | 1000000 | cuda | PASS | 34.195 | 34.195 | 3.423749 | 4.178490 | 0.819375 | 280.52 | — |
| R | 1000000 | cpu | PASS | 366.196 | 366.196 | 3.423749 | 4.178490 | 0.819375 | — | — |

| model | N | \|value_cuda - value_cpu\| | \|upper_cuda - upper_cpu\| | CUDA/CPU speed |
|---|---:|---:|---:|---:|
| Q | 10001 | 3.61e-16 | 2.78e-16 | 1.23x |
| Q | 100001 | 2.89e-15 | 6.11e-16 | 6.17x |
| Q | 1000001 | 8.40e-15 | 7.44e-15 | 9.24x |
| R | 10000 | 2.22e-15 | 8.88e-16 | 1.26x |
| R | 100000 | 1.87e-14 | 1.78e-15 | 6.30x |
| R | 1000000 | 4.44e-14 | 2.04e-14 | 10.71x |
Results SHA-256 (committed `c9d670c3` before stop): `e49b7340ef344f671b1b02208735dd27f3379f4843faad2b5a8021f1990eeeec` (7110 B); readback: 0 sessions, 0 active assignments.
CU: task 0.77 displayed / 0.93 conservative (cap 40); December 87.23 displayed / 92.20 conservative of 200 (hard 185); balance 207.66 CU.
Next change to try: adaptive step-size extragradient or entropic mirror-prox (§183) to raise `efficiency_bound` per 1000 iterations at N=10^6.
