# #1297 `maximin_design` FW vs mirror-prox, CPU vs CUDA (Tesla T4)
GPU: Tesla T4 (cap 7.5, 15360 MiB, driver 580.82.07) | CPU: Intel(R) Xeon(R) CPU @ 2.00GHz (2 threads) | Python 3.13.16 | torch 2.14.1+cu130 | CUDA 13.0 | lib `701b504b` | science 7200.0 s
Status: 10 PASS, 5 BLOCKED (900 s row limit), 1 interrupted at 7200 s science limit; fresh CPU cert (rtol 1e-10): 10/10 PASS; CU: task 2.66 displayed / 2.71 conservative (Dec 89.89 / 94.91 of 200).
| K | m | Method | Dev | Status | s | ms/it | it | ratio_bound | worst_eff | peak_B | cert |
|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 8 | 100 | frank_wolfe | cuda | PASS | 101.26 | 50.63 | 2000 | 0.985884 | 0.776866 | 8587264 | PASS |
| 8 | 100 | frank_wolfe | cpu | PASS | 42.14 | 21.07 | 2000 | 0.985884 | 0.776866 | 0 | PASS |
| 8 | 100 | mirror_prox | cuda | PASS | 69.24 | 138.49 | 500 | 0.996279 | 0.776964 | 8585728 | PASS |
| 8 | 100 | mirror_prox | cpu | PASS | 28.77 | 57.55 | 500 | 0.996279 | 0.776964 | 0 | PASS |
| 8 | 1000 | frank_wolfe | cuda | BLOCKED | 900.00 | - | - | - | - | 0 | - |
| 8 | 1000 | frank_wolfe | cpu | PASS | 313.41 | 156.70 | 2000 | 0.992532 | 0.775985 | 0 | PASS |
| 8 | 1000 | mirror_prox | cuda | BLOCKED | 900.00 | - | - | - | - | 0 | - |
| 8 | 1000 | mirror_prox | cpu | PASS | 298.66 | 597.32 | 500 | 0.995729 | 0.776577 | 0 | PASS |
| 32 | 100 | frank_wolfe | cuda | PASS | 204.51 | 102.26 | 2000 | 0.992049 | 0.732304 | 8728064 | PASS |
| 32 | 100 | frank_wolfe | cpu | PASS | 76.62 | 38.31 | 2000 | 0.992049 | 0.732304 | 0 | PASS |
| 32 | 100 | mirror_prox | cuda | PASS | 130.29 | 260.57 | 500 | 0.996664 | 0.731984 | 8718848 | PASS |
| 32 | 100 | mirror_prox | cpu | PASS | 48.98 | 97.95 | 500 | 0.996664 | 0.731984 | 0 | PASS |
| 32 | 1000 | frank_wolfe | cuda | BLOCKED | 900.00 | - | - | - | - | 0 | - |
| 32 | 1000 | frank_wolfe | cpu | BLOCKED | 900.00 | - | - | - | - | 0 | - |
| 32 | 1000 | mirror_prox | cuda | BLOCKED | 900.00 | - | - | - | - | 0 | - |
| 32 | 1000 | mirror_prox | cpu | RUNNING* | - | - | - | - | - | 0 | - |
Pairs (`|rb_cuda - rb_cpu|`, `cpu_s/cuda_s`): (8,100) FW `6.64e-12`, `0.416x`; MP `2.22e-16`, `0.416x`; (32,100) FW `1.11e-16`, `0.375x`; MP `1.22e-15`, `0.376x`. At m=1000 all 4 CUDA rows hit 900 s (`*` last CPU row hit 7200 s science cap).
Next change to try: batch per-scenario `maximin_design` operations over K (eliminating per-scenario Python/kernel-launch overhead) and apply §189 safe screening before re-testing CUDA vs CPU.
