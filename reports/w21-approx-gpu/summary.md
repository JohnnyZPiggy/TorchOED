# W21 approximate-design CPU/CUDA curve - Issue #685

Measured cells: **20 PASS, 2 TIMEOUT, 8 NOT_RUN**; warm-up: 1 PASS. Both CUDA million-candidate seeds 0 and 1 hit the configured 7200 s caps. G3 (b) remains incomplete; its five million-candidate pairs are NOT_RUN.

Library `fc730da031ab493b2aa6f1b9972455c004034dc5`; driver `6201f34f4baabfb5876a077d56b3e784044af765`. Frozen defaults: D, p=10, tol=1e-9, max_iter=100000; CPU-generated full quadratic. Transfer + call + CUDA synchronization timed. One CUDA warm-up seed 99 excluded. Existing driver executes each cell in a fresh subprocess; CUDA synchronization/context initialization precedes its timer.

Task CU 9.47; November ledger before >=40.38, after >=49.85 / 200 (hard stop 185). No purchase. Allocation/cleanup details: runtime.json and cleanup.json.

Cleanup: 5 allocation attempts confirmed released; 1 local preflight interruption without allocation.

Independent CPU float64 dense rescore and same-host pairs: `{'dense': {'PASS': 21, 'FAIL': 0, 'NOT_RUN': 0}, 'pairs': {'PASS': 10, 'FAIL': 0, 'NOT_RUN': 5}}`. Command: `python reports/w21-approx-gpu/rescore.py`.

Architect scope stop: [binding ruling](https://github.com/JohnnyZPiggy/TorchOED/issues/685#issuecomment-7262784307)
> stopped by Architect ruling 2026-11-29 after the seed-0 CUDA TIMEOUT; 9 × 7 200 s exceeds the 8 h wall cap

The current cell was allowed to finish or hit its cap; a transport-only guard marks later cells NOT_RUN without importing torch. Completed/current numerical code was unchanged.

## Host r2-L4
Observed: {"nvidia_smi": [{"name": "NVIDIA L4", "memory_total_mib": 23034, "driver_version": "580.82.07"}], "torch": {"status": "AVAILABLE", "version": "2.14.1+cu130", "cuda": "13.0", "name": "NVIDIA L4", "capability": [8, 9]}}; Python/torch/CUDA: {"torch": "2.14.1+cu130", "cuda": "13.0", "python": "3.13.16 (main, Oct  1 2026, 15:40:24) [GCC 13.3.0]"}; RAM 56863301632 bytes; CPU threads recorded per row. Artifact: final download.

| m | device | seed | status | seconds | iterations | beta | logdet | support | peak GPU bytes | peak RSS bytes | threads |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10000 | cuda | 0 | PASS | 13.140018091000002 | 14149 | 0.999999999044442 | -8.400897978234282 | 26 | 12051968 | 1036988416 | 6 |
| 10000 | cuda | 1 | PASS | 3.0613863440000273 | 2994 | 0.9999999990136376 | -8.630145191646857 | 26 | 12051968 | 1037225984 | 6 |
| 10000 | cuda | 2 | PASS | 3.344496183000018 | 3300 | 0.9999999990099223 | -8.849373157403733 | 26 | 12051968 | 1037619200 | 6 |
| 10000 | cuda | 3 | PASS | 3.1657885040000053 | 3084 | 0.9999999990508014 | -8.725244662578524 | 26 | 12051968 | 1037111296 | 6 |
| 10000 | cuda | 4 | PASS | 0.9877124960000003 | 740 | 0.9999999990670257 | -8.800607518596873 | 22 | 12051968 | 1037283328 | 6 |
| 10000 | cpu | 0 | PASS | 8.024874378999982 | 13956 | 0.9999999990423598 | -8.400897978234287 | 26 | 0 | 559075328 | 6 |
| 10000 | cpu | 1 | PASS | 1.6157087419999812 | 2994 | 0.9999999990136395 | -8.630145191646854 | 26 | 0 | 558231552 | 6 |
| 10000 | cpu | 2 | PASS | 1.804801789999999 | 3384 | 0.999999999075459 | -8.84937315740373 | 26 | 0 | 559165440 | 6 |
| 10000 | cpu | 3 | PASS | 1.7233052769999802 | 3084 | 0.9999999990508023 | -8.725244662578527 | 26 | 0 | 558944256 | 6 |
| 10000 | cpu | 4 | PASS | 0.4011522170000035 | 740 | 0.9999999990670252 | -8.800607518596873 | 22 | 0 | 559575040 | 6 |
| 100000 | cuda | 0 | PASS | 8.102413278 | 5522 | 0.9999999990245773 | -7.949527497485517 | 24 | 43730432 | 1041137664 | 6 |
| 100000 | cuda | 1 | PASS | 10.338694237999988 | 7133 | 0.9999999990011297 | -8.038675907994042 | 25 | 43730944 | 1041285120 | 6 |
| 100000 | cuda | 2 | PASS | 5.357089544000019 | 3585 | 0.9999999991664753 | -8.060299014959055 | 25 | 43730432 | 1041092608 | 6 |
| 100000 | cuda | 3 | PASS | 3.2087292580000053 | 2061 | 0.9999999990705148 | -7.994928121314123 | 24 | 43730432 | 1041256448 | 6 |
| 100000 | cuda | 4 | PASS | 57.89826187400001 | 41211 | 0.9999999990404902 | -8.010367063164777 | 30 | 43730944 | 1045082112 | 6 |
| 100000 | cpu | 0 | PASS | 14.614302905999978 | 5499 | 0.999999999050132 | -7.949527497485519 | 24 | 0 | 613847040 | 6 |
| 100000 | cpu | 1 | PASS | 19.09737486800003 | 7231 | 0.9999999991846951 | -8.03867590799404 | 25 | 0 | 613347328 | 6 |
| 100000 | cpu | 2 | PASS | 9.40077005300003 | 3530 | 0.9999999990215755 | -8.06029901495905 | 25 | 0 | 613523456 | 6 |
| 100000 | cpu | 3 | PASS | 6.714892873999986 | 2541 | 0.9999999990332047 | -7.994928121314099 | 24 | 0 | 612720640 | 6 |
| 100000 | cpu | 4 | PASS | 86.26996664900003 | 32050 | 0.9999999990182671 | -8.010367063164798 | 30 | 0 | 613613568 | 6 |
| 1000000 | cuda | 0 | TIMEOUT | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable |
| 1000000 | cuda | 1 | TIMEOUT | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable |
| 1000000 | cuda | 2 | NOT_RUN | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable |
| 1000000 | cuda | 3 | NOT_RUN | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable |
| 1000000 | cuda | 4 | NOT_RUN | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable |
| 1000000 | cpu | 0 | NOT_RUN | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable |
| 1000000 | cpu | 1 | NOT_RUN | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable |
| 1000000 | cpu | 2 | NOT_RUN | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable |
| 1000000 | cpu | 3 | NOT_RUN | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable |
| 1000000 | cpu | 4 | NOT_RUN | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable |

| m | CPU n / median [min,max] s | CUDA n / median [min,max] s | CPU/CUDA median ratio | certified pairs |
|---|---|---|---|---|
| 10000 | 5 / 1.72331 [0.401152, 8.02487] | 5 / 3.16579 [0.987712, 13.14] | 0.5443526233109277 | 5/5 |
| 100000 | 5 / 14.6143 [6.71489, 86.27] | 5 / 8.10241 [3.20873, 57.8983] | 1.8036975410377205 | 5/5 |
| 1000000 | 5 NOT_RUN | 2 TIMEOUT / 3 NOT_RUN | unavailable | 0/5 |

Transport history: the first driver commit was replaced before scientific execution to serialize the tensor criterion as a float. H100 unavailable; first A100 allocation interrupted for that repair (cleanup PASS); first L4 local preflight interrupted without allocation. Corrected-source device outcomes are preserved in runtime.json. Transient checkpoint timeouts recovered without rerunning completed cells.

Ratios for incomplete or failed pairs are descriptive only. Equal-quality speedup in rescore.json requires all five certified pairs to PASS.

Next change to try: the Architect-queued fixed-iteration curve at 1e6/1e7, after this PR merges and that task STARTs; profile the dense sensitivity solve before a gate-reviewed backend change. No tuning or library change in this task.

Local validation: full suite 434 PASS, 0 FAIL, 1 CUDA SKIP (307.19 s); CPU m=20 driver smoke and independent dense oracle 1 PASS, 0 FAIL (Windows resource field stub only for that smoke). No B0 rerun: exact-design search is unchanged.

Downloaded external artifact: SHA-256 `01876bd843c5ce74bd564ac159e63ba6dda314f5bfe1545343ae5df7fc6fb2c6`, 25022 bytes.
