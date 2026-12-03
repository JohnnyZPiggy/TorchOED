# W22 fixed-source shared-prior CPU/CUDA curve (#838)

Science PASS: 20/20 calls, 10/10 fresh CPU/CUDA comparisons PASS (rtol=atol1e-10).
Accepted source `f5028eba76af68a8fffe9bb25462b8cc7678174b`; checkout `f5028eba76af68a8fffe9bb25462b8cc7678174b`; executed adapter `4c84330b485f9c20fc51783f856e1a09697066d4`.
Observed device {'nvidia_smi': [{'name': 'Tesla T4', 'memory_total_mib': 15360, 'driver_version': '580.82.07'}], 'torch': {'status': 'AVAILABLE', 'version': '2.14.1+cu130', 'cuda': '13.0', 'name': 'Tesla T4', 'capability': [7, 5]}}; environment {'python': '3.13.16', 'torch': '2.14.1+cu130', 'cuda': '13.0', 'threads': 1, 'interop_threads': 1, 'OMP': '1', 'MKL': '1', 'cpu': 'Intel(R) Xeon(R) CPU @ 2.00GHz'}.
One allocation, seeds0–4; same CPU-generated float64 logistic F/uniform weights copied to CUDA; p2,prior_batch_size32,max_iter50,tol1e-9; order alternates by seed parity. No warm-up,repeat,source change or extra small-oracle run.
Same-host medians below; paired ratio is median of CPU/CUDA call ratios, not a cross-host comparison. Generation/transfer/scoring excluded, CUDA synchronized around public calls.

| m | N | CPU median s | CUDA median s | paired CPU/CUDA |
|---:|---:|---:|---:|---:|
| 10000 | 32 | 0.351338 | 0.796840 | 0.409612 |
| 100000 | 129 | 26.812911 | 28.255750 | 0.954587 |

Max absolute fresh CPU/CUDA errors {'value': 0.0, 'bound': 0.0}. Returned-vs-fresh max errors: value 2.22045e-15, bound 1.44329e-15.
Iterations [50]; fresh finite-surrogate bounds 0.850938759567–0.926300882403; capped results retained, no convergence or true-prior/MC confidence claim.
All weights nonnegative=True; max |sum-1|=4.44089e-16. Unequal final prior chunk N129 reduced by raw sums/counts before maximum.
Shared independent scorer uses existing weighted_information/d_optimality plus dense inverse on each CPU scenario, then mean objective/sensitivities before certificate. No optimization-sample independent-MC claim.
Raw per-call setup/transfer/scoring times and load are retained. GPU memory is allocator peak-minus-precall live allocation; RSS is process-wide cumulative peak, not per-call or CUDA memory.
Science 299.308s; guarded allocation upper 515.515s; authenticated stop/readback before12:30UTC; science1500s/allocation1800s/task2CU limits.
Observed 1.32CU/hr; task displayed0.12/conservative0.19CU; December displayed2.92/conservative3.20CU (hard185/budget200); balance291.97CU.
Colab runtime released: yes; authenticated0assignments,0.00CU/hr; explicit stop, zero sessions recorded.
Local environment repair: missing task-owned D: temporary directory created before allocation; preserved failed local preflight then successful preflight. No numerical source or experiment change.
Operational status BLOCKED, error LOCAL_CONTROLLER_DISAPPEARED, driver_exit 0; any transport discrepancy retained verbatim in runtime.json alongside earlier captured exit evidence, without rerunning science.
Next change to try: review this fixed-source equal-settings evidence and its negative/partial outcomes; no automatic new variant or rerun.
