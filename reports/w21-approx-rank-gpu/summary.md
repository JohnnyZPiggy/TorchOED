# Merged rank-two CPU/CUDA convergence curve (#748)

Source `878c221dac9988901824c429bd071b7ae89ba479`; driver `53b0184e4005c0dd6ef958e5d3fad4de1256ac3e`. One fresh host, unchanged attempt_approx_w21 list: p=10, m=10000/100000/1000000, seeds0â€“4 CPU/CUDA, one CUDA warm-up. Default tol=1e-9, max_iter=100000, per-call cap300s. Science cap3000s, allocation cap3600s, task cap4CU, hard UTC deadline2026-12-02 00:00. No new baseline run, cells, tuning or library edits.

Observed device: {"nvidia_smi": [{"name": "NVIDIA L4", "memory_total_mib": 23034, "driver_version": "580.82.07"}], "torch": {"status": "AVAILABLE", "version": "2.14.1+cu130", "cuda": "13.0", "name": "NVIDIA L4", "capability": [8, 9]}}
Environment: {"torch": "2.14.1+cu130", "cuda": "13.0", "python": "3.13.16 (main, Oct  1 2026, 15:40:24) [GCC 13.3.0]"}
Host RAM bytes: 56863301632. Torch threads: 6.

| m | device | completed certified | median seconds | median iterations | min certificate |
|---|---|---|---|---|---|
| 10000 | cpu | 5 | 2.2354656649999924 | 3084 | 0.9999999990136402 |
| 10000 | cuda | 5 | 4.880688467999988 | 3084 | 0.9999999990136381 |
| 100000 | cpu | 5 | 9.066046255999993 | 6023 | 0.9999999990404925 |
| 100000 | cuda | 5 | 10.970014574999993 | 5492 | 0.9999999990069357 |
| 1000000 | cpu | 5 | 37.29754543899992 | 3561 | 0.999999999028973 |
| 1000000 | cuda | 5 | 21.01914148200001 | 3942 | 0.9999999990329501 |

| m | certified pairs | CPU/CUDA median ratio | five-pair speedup |
|---|---|---|---|
| 10000 | 5/5 | 0.45802260883002904 | 0.45802260883002904 |
| 100000 | 5/5 | 0.8264388523841135 | 0.8264388523841135 |
| 1000000 | 5/5 | 1.7744561770489111 | 1.7744561770489111 |

Row status counts (including warm-up): {"PASS": 31}. Dense and paired checks: {"dense": {"PASS": 31, "FAIL": 0, "NOT_RUN": 0}, "pairs": {"PASS": 15, "FAIL": 0, "NOT_RUN": 0}}.
Every completed support, weight, value, certificate, iteration count, memory and duration is preserved in results.json. Incomplete groups are not five-pair speedup claims. Each host is presented independently; no cross-host ratio against #753.

Rescore is byte-identical to reports/w21-approx-gpu-2/rescore.py and retains its1e-9 threshold. Run from repository root with one CPU thread. Local rescore environment: {"torch": "2.15.0+cpu", "python": "3.14.6 | packaged by Anaconda, Inc. | (main, Jul  9 2026, 14:29:05) [MSC v.1942 64 bit (AMD64)]", "threads": 1, "device": "cpu", "dtype": "float64"}.

Controller status and allocation failures are preserved in runtime.json. Initial local preflight failed because task-owned temp-root did not exist. Created the designated D: directory; preflight passed before any allocation. No product/dependency change.

Cost: task 0.58 CU; December approximately 1.82/200 CU (hard stop185); balance 293.07 CU. Displayed deltas have0.01CU precision and may lag billing. Cleanup: PASS. Authenticated final readback is in cleanup.json. Colab runtime released: yes.


Source limitation: integrated main CI later exposed a Windows/Python 3.11 symmetric-weight trajectory failure in #742. Corrective PR #773 is independent and is not measured by this frozen source curve. These returned-support rescores pass at the unchanged threshold.

Next change to try: finish the independent symmetric-trajectory correction in PR #773 before treating this frozen curve as evidence for a corrected implementation.
