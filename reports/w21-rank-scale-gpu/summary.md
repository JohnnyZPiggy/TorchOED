# Corrected-source fixed-iteration scaling (#775)

Frozen library source `96f7ed7c9e620707601d62d4fc774bfed77caaf2`; driver `351dcfd9547abb4561655113bc11824e50fa26e6`. Integrated main prerequisite CI46769155183 and corrected-source push CI46768945529 were green before CLAIM.

Unchanged attempt_approx_iter_w21: p=10, quadratic features of three uniform factors; m=100000/1000000/10000000; seeds0â€“4 CPU/CUDA; k=0 and200; one CUDA warm-up. Fresh cells, default tolerance, per-call cap300s, science3000s, allocation3600s, task4CU; hard deadline2026-12-02 01:10 UTC. No new convergence sweep, baseline or source tuning.

Fixed-iteration outputs are partial designs with their actual certificates; PASS means completed and independently rescored, not optimal convergence. Time per reported iteration is the unchanged (t200âˆ’t0)/reported_iterations calculation, including any consumed replay work. Negative or incomplete measurements are retained.

Observed device: {"nvidia_smi": [{"name": "Tesla T4", "memory_total_mib": 15360, "driver_version": "580.82.07"}], "torch": {"status": "AVAILABLE", "version": "2.14.1+cu130", "cuda": "13.0", "name": "Tesla T4", "capability": [7, 5]}}
Environment: {"torch": "2.14.1+cu130", "cuda": "13.0", "python": "3.13.16 (main, Oct  1 2026, 15:40:24) [GCC 13.3.0]"}
Host RAM bytes: 13605810176. Threads: 1.

| m | device | setup n | setup median s | iteration n | iteration median s | iteration min/max s |
|---|---|---|---|---|---|---|
| 100000 | cpu | 5 | 0.1138456280000355 | 5 | 0.0036123441900002716 | (0.0033154118100003414, 0.0046986501549992) |
| 100000 | cuda | 5 | 0.2683853099999851 | 5 | 0.0033268237999999426 | (0.003115388289999714, 0.0035780661050000616) |
| 1000000 | cpu | 5 | 1.9531256640000265 | 5 | 0.04128697551000073 | (0.03964807598499988, 0.14164401168500035) |
| 1000000 | cuda | 5 | 0.37461175400005686 | 5 | 0.009824888630000146 | (0.009311071454999932, 0.012830751404999887) |
| 10000000 | cpu | 5 | 21.970023684999887 | 5 | 0.870126986250001 | (0.867629848575001, 0.8777958917549995) |
| 10000000 | cuda | 5 | 1.2656880310000815 | 5 | 0.08149908148000008 | (0.08078988981000065, 0.08390776755500041) |

| m | CPU/CUDA per-iteration median ratio |
|---|---|
| 100000 | 1.0858237187074151 |
| 1000000 | 4.202284327573097 |
| 10000000 | 10.676525065666299 |

| m | device | k | completed n | reported iterations min/max | certificate min/max | peak GPU bytes | peak RSS bytes |
|---|---|---|---|---|---|---|---|
| 100000 | cpu | 0 | 5 | (0, 0) | (0.13945587767549317, 0.16965567933111464) | 0 | 606318592 |
| 100000 | cpu | 200 | 5 | (200, 200) | (0.9930762371092383, 0.9959963561041922) | 0 | 614989824 |
| 100000 | cuda | 0 | 5 | (0, 0) | (0.13945587767549317, 0.1696556793311147) | 42926592 | 1001226240 |
| 100000 | cuda | 200 | 5 | (200, 200) | (0.993076237109239, 0.9973533567794055) | 44533248 | 1063604224 |
| 1000000 | cpu | 0 | 5 | (0, 0) | (0.1487215121280396, 0.15537848479957297) | 0 | 930172928 |
| 1000000 | cpu | 200 | 5 | (200, 200) | (0.9929887181008802, 0.9962579506567663) | 0 | 976121856 |
| 1000000 | cuda | 0 | 5 | (0, 0) | (0.14872151212803963, 0.15537848479957297) | 352525824 | 1108439040 |
| 1000000 | cuda | 200 | 5 | (200, 200) | (0.9930441578873795, 0.9979994767519569) | 368531968 | 1170939904 |
| 10000000 | cpu | 0 | 5 | (0, 0) | (0.14424688949330916, 0.1483238596831085) | 0 | 4234215424 |
| 10000000 | cpu | 200 | 5 | (200, 200) | (0.9962453079484832, 0.9976657218337046) | 0 | 4406185984 |
| 10000000 | cuda | 0 | 5 | (0, 0) | (0.1442468894933092, 0.14832385968310852) | 3448525824 | 2146353152 |
| 10000000 | cuda | 200 | 5 | (200, 200) | (0.9961233685543571, 0.998592772017363) | 3608531968 | 2146430976 |

Status counts including warm-up: {"PASS": 61}. Independent dense rescore: {"PASS": 61, "FAIL": 0, "NOT_RUN": 0}. Every PASS support is rescored, including10^7; unchanged1e-9 relative threshold. The rescore differs from reports/w21-approx-iter-gpu/rescore.py only by removal of the two-line optional-skip branch. Raw per-seed timing differences, actual iterations, values, weights, certificates and peaks are retained.

Local rescore environment: {"torch": "2.15.0+cpu", "python": "3.14.6 | packaged by Anaconda, Inc. | (main, Jul  9 2026, 14:29:05) [MSC v.1942 64 bit (AMD64)]", "threads": 1, "device": "cpu", "dtype": "float64"}. No cross-host speedup claim against earlier runs.

Allocation/controller/cleanup evidence and sanitized provider errors are retained in runtime.json and cleanup.json. Task 0.44CU; December approximately 2.26/200 (hard185); balance 292.63CU. Displayed precision0.01CU; billing may lag. Authenticated cleanup: PASS. Colab runtime released: yes.

Conservative rate-times-controller-wall upper bound: 0.58 CU this task, approximately 2.4 CU for December including the prior ledger. This includes preallocation/cleanup overhead and protects against delayed displayed billing.

Next change to try: review the observed setup, memory and per-iteration scale, including every incomplete or negative cell, before authorizing further changes.
