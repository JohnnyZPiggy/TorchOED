# Fresh right-solve CPU/CUDA convergence curve (#753)

PARTIAL: all 15 measured CUDA calls and 14/15 CPU calls certified; CPU m=1000000 seed=3 reached the unchanged 300-second per-call timeout. No reruns or tuning. Warm-up is excluded from timings.

Source `6222fd823b7b95f50b2cf0bb8c8daabe0fe1f99d`; driver `d46daec89fca5ac13001ccbffa8c3bebab889248`. Driver edits are only the source pin and `cells=attempt_approx_w21`. One fresh host, seeds 0â€“4, float64 p=10, default tol=1e-9 and max_iters=100000. Science cap 3000 seconds, allocation cap 3600 seconds, task cap 4 CU; declared hard deadline 2026-12-01 20:20 UTC.

NVIDIA L4 (23034 MiB), driver 580.82.07; Python 3.13.16; torch 2.14.1+cu130; CUDA 13.0. CPU and CUDA measured on this same host, torch threads=6; host RAM 56863301632 bytes. Warm-up CUDA m=10000 seed=99. Allocation began 2026-12-01 18:57:59 UTC. H100 and A100 allocation failures are preserved with sanitized stderr.

| m | CPU n | CPU median s | CUDA n | CUDA median s | certified pairs | CPU/CUDA median ratio | full-pair speedup |
|---|---|---|---|---|---|---|---|
| 10000 | 5 | 1.764898490 | 5 | 3.207549089 | 5/5 | 0.550232729 | 0.5502327294233996 |
| 100000 | 5 | 15.954327596 | 5 | 8.044282552 | 5/5 | 1.983312681 | 1.983312681133181 |
| 1000000 | 4 | 149.444191475 | 5 | 28.891909919 | 4/5 | 5.172527254 | NOT_RUN (incomplete pairs) |


| m | device | certified calls | median iterations | minimum certificate |
|---|---|---|---|---|
| 10000 | cpu | 5/5 | 3084 | 0.99999999901363912 |
| 10000 | cuda | 5/5 | 3084 | 0.99999999901364056 |
| 100000 | cpu | 5/5 | 5763 | 0.99999999902775261 |
| 100000 | cuda | 5/5 | 5568 | 0.99999999903413017 |
| 1000000 | cpu | 4/5 | 3485.5 | 0.99999999900597147 |
| 1000000 | cuda | 5/5 | 3820 | 0.99999999900475145 |

The 1e6 median ratio uses four CPU and five CUDA calls and is not a five-pair speedup claim. Every completed row retains time, iterations, beta, logdet, support and weights; memory and environment are in results.json. CPU seed=3 has no invented partial result.

Dense CPU float64 rescore: 30 PASS / 0 FAIL, including warm-up. Paired CPU/CUDA certificate and value checks: 14 PASS / 0 FAIL / 1 NOT_RUN. Regenerate with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python reports/w21-approx-gpu-2/rescore.py`. The local rescore uses Python 3.14.6 and torch 2.15.0+cpu; its versions are recorded in rescore.json.

The CLI work-exec monitor returned TIMEOUT/WORK_EXEC_FAILED while remote science continued. A bounded checkpoint recovery watcher obtained all 31 rows and driver exit 0 before resuming the original controller; no remote science was restarted. Original controller transport failure remains in runtime.json. The controller explicitly stopped the session and confirmed cleanup.

Cost: displayed balance 294.68 â†’ 293.65 CU; task 1.03 CU; December month-to-date approximately 1.24 / 200 CU (hard stop 185). L4 rate while active 2.33 CU/hr. Display precision 0.01 CU, billing may lag. Authenticated final readback: 0 sessions, 0 assignments, 0.00 CU/hr, balance 293.65 CU. Colab runtime released: yes.

Next change to try: Architect review of this partial curve and independent CPU A/B evidence (#752) before authorizing any further implementation or measurement.
