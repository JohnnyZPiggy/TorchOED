# W21 approximate-design profile: BLOCKED partial evidence (#702)

Library `34aa9a07854092eb52a661b0afc6a492c23f5e5b`; driver `091599de47edc3a4ffd65db207e47828208763a7`. Frozen D, p=10, CPU-generated quadratic float64 F, default tol=1e-9; transfer included in synchronized timing. One untimed CUDA k=0 warm-up, then CUDA seeds 0–4 and CPU seeds 0–4, k=0 then k=5. Four profile calls follow; each has its own unprofiled k=0 warm-up. No library changes.

Bounds: 900 s/call, 6,300 s science, 7,200 s allocation; conservative hard deadline 2026-12-01 16:15 UTC. Controller probes assignment and controller liveness every 30 s and downloads checkpoints. Pinned controller local preflight PASS. H100, A100 and L4 allocation attempts failed; each had explicit stop and zero-assignment readback before trying the next device.

Observed device: {'nvidia_smi': [{'name': 'Tesla T4', 'memory_total_mib': 15360, 'driver_version': '580.82.07'}], 'torch': {'status': 'AVAILABLE', 'version': '2.14.1+cu130', 'cuda': '13.0', 'name': 'Tesla T4', 'capability': [7, 5]}}. Environment: {'torch': '2.14.1+cu130', 'cuda': '13.0', 'python': '3.13.16 (main, Oct  1 2026, 15:40:24) [GCC 13.3.0]'}; RAM 13605818368 bytes. Threads and peak GPU/RSS bytes are recorded per call in results.json.

Calls including warm-up: {'PASS': 24, 'ERROR': 1}. Independent dense CPU rescore at m=10^6, k=5: {'PASS': 11, 'FAIL': 0}; CPU environment: {'torch': '2.15.0+cpu', 'python': '3.14.6 | packaged by Anaconda, Inc. | (main, Jul  9 2026, 14:29:05) [MSC v.1942 64 bit (AMD64)]', 'threads': 8, 'device': 'cpu', 'dtype': 'float64'}.

CU task 0.19; December month to date approximately 0.21 (includes approximately 0.02 CU connectivity probe); displayed balance precision is 0.01 CU. Cleanup: PASS; fresh final readback in cleanup.json.

The CUDA m=10^6 profiler child was killed by signal 9 (returncode -9); the only diagnostic was profiler_start. Cause is unconfirmed; OOM is not established. All 20 timed calls passed, three of four profile calls passed, and the warm-up passed. The frozen driver subsequently completed the last CPU profile before the failure was observed by the controller. No rerun or tuning followed. Transport PASS and the inherited checkpoint PASS are not scientific completion; results.json is explicitly BLOCKED. The missing CUDA profile prevents the full Definition of Done.

## Timings

Per-iteration seconds = (t5 − t0) / actual iterations5, retained as-is. Each device median is over its own seeds. CPU/CUDA ratios are fixed-iteration costs, not time to equal convergence. Profiles include setup and one final certificate as well as five iterations.

| device | pairs | median setup s | median iteration s | iteration min–max s |
|---|---|---|---|---|
| cpu | 5/5 | 1.99028316 | 0.130952852 | 0.026095768–0.23922552 |
| cuda | 5/5 | 11.7796202 | 11.5266028 | 11.3519578–11.7539098 |

CPU/CUDA median per-iteration ratio: 0.0113609235. The t_it(10^6)/t_it(10^5) comparisons against #698 are NOT_RUN: this host has a T4, whereas #698 used L4. No cross-GPU scaling claim is made.

| seed | CPU iterations | CUDA iterations | absolute logdet difference |
|---|---|---|---|
| 0 | 5 | 5 | 0.0226493522 |
| 1 | 5 | 5 | 0.0130785504 |
| 2 | 5 | 5 | 8.8817842e-16 |
| 3 | 5 | 5 | 0 |
| 4 | 5 | 5 | 3.55271368e-15 |

## Per-call results

| kind | m | device | seed | k | status | seconds | iterations | beta | logdet | support |
|---|---|---|---|---|---|---|---|---|---|---|
| approx_iter | 100000 | cuda | 99 | 0 | PASS | 0.7161432030000014 | 0 | 0.1569108545954376 | -9.609306897145192 | 10 |
| approx_iter | 1000000 | cuda | 0 | 0 | PASS | 12.461076122999998 | 0 | 0.14872151212803963 | -9.345271105423722 | 10 |
| approx_iter | 1000000 | cuda | 0 | 5 | PASS | 69.89436000999999 | 5 | 0.7966830182458512 | -7.972502243567316 | 14 |
| approx_iter | 1000000 | cuda | 1 | 0 | PASS | 11.728429489999996 | 0 | 0.14879141715151536 | -9.368051193002977 | 10 |
| approx_iter | 1000000 | cuda | 1 | 5 | PASS | 70.49797832600001 | 5 | 0.7224161928443912 | -8.022000322456385 | 14 |
| approx_iter | 1000000 | cuda | 2 | 0 | PASS | 11.714842329999954 | 0 | 0.14961412402397206 | -9.294439693296415 | 10 |
| approx_iter | 1000000 | cuda | 2 | 5 | PASS | 70.31355481699995 | 5 | 0.7831775170428996 | -7.912876603949358 | 15 |
| approx_iter | 1000000 | cuda | 3 | 0 | PASS | 11.94646826600001 | 0 | 0.15537848479957295 | -9.35914845016779 | 10 |
| approx_iter | 1000000 | cuda | 3 | 5 | PASS | 69.57948205000002 | 5 | 0.7812499512114328 | -8.014807087975536 | 15 |
| approx_iter | 1000000 | cuda | 4 | 0 | PASS | 11.779620215000023 | 0 | 0.15072716927817525 | -9.357525447796553 | 10 |
| approx_iter | 1000000 | cuda | 4 | 5 | PASS | 68.53940905900004 | 5 | 0.6857025209944223 | -8.059601351483119 | 15 |
| approx_iter | 1000000 | cpu | 0 | 0 | PASS | 2.4587219260000666 | 0 | 0.1487215121280396 | -9.345271105423723 | 10 |
| approx_iter | 1000000 | cpu | 0 | 5 | PASS | 2.5892007659999763 | 5 | 0.7979579266960138 | -7.995151595767693 | 14 |
| approx_iter | 1000000 | cpu | 1 | 0 | PASS | 2.1575841340001034 | 0 | 0.14879141715151528 | -9.368051193002977 | 10 |
| approx_iter | 1000000 | cpu | 1 | 5 | PASS | 2.606927644999928 | 5 | 0.7850352312297854 | -8.008921772105031 | 14 |
| approx_iter | 1000000 | cpu | 2 | 0 | PASS | 1.99028315999999 | 0 | 0.1496141240239721 | -9.294439693296416 | 10 |
| approx_iter | 1000000 | cpu | 2 | 5 | PASS | 3.1864107610000474 | 5 | 0.7831775170428998 | -7.912876603949359 | 15 |
| approx_iter | 1000000 | cpu | 3 | 0 | PASS | 1.9825778440000477 | 0 | 0.155378484799573 | -9.35914845016779 | 10 |
| approx_iter | 1000000 | cpu | 3 | 5 | PASS | 2.8190851179999754 | 5 | 0.7812499512114331 | -8.014807087975536 | 15 |
| approx_iter | 1000000 | cpu | 4 | 0 | PASS | 1.9882145450000053 | 0 | 0.15072716927817534 | -9.357525447796553 | 10 |
| approx_iter | 1000000 | cpu | 4 | 5 | PASS | 2.642978803999995 | 5 | 0.6857025209944223 | -8.059601351483115 | 15 |
| approx_prof | 100000 | cuda | 0 | 5 | PASS | 0.09365309099996466 | 5 | 0.7811214557274421 | -8.279876045157259 | 15 |
| approx_prof | 100000 | cpu | 0 | 5 | PASS | 0.15407830000003742 | 5 | 0.7811214557274432 | -8.279876045157254 | 15 |
| approx_prof | 1000000 | cuda | 0 | 5 | ERROR | — | — | — | — | — |
| approx_prof | 1000000 | cpu | 0 | 5 | PASS | 2.683236854000029 | 5 | 0.7979579266960138 | -7.995151595767693 | 14 |

## Profiles

Times below are microseconds. CUDA uses self_device_time_total / device_time_total (current torch names for CUDA self / total time); CPU uses self_cpu_time_total / cpu_time_total. Sorted by self time, top 15; wall seconds exclude profile teardown.

### m=100000, cuda: PASS, wall=0.093653091 s

| operation | count | self us | total us |
|---|---|---|---|
| aten::linalg_solve_triangular | 6 | 11387.925 | 11808.616 |
| void batch_trsm_left_kernel<double, 64, 4, 3, false, false, false>(cublasTrsmBatchParams2<double>, double, double const*, int) | 6 | 11387.925 | 11387.925 |
| aten::addmv_ | 10 | 8851.737 | 8851.737 |
| void gemv2T_kernel_val<int, int, double, double, double, double, 128, 16, 2, 2, false, false, cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<double const>, cublasGemvTensorStridedBatched<double const>, cublasGemvTensorStridedBatched<double>, double> >(cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<double const>, cublasGemvTensorStridedBatched<double const>, cublasGemvTensorStridedBatched<double>, double>, double, double) | 10 | 8851.737 | 8851.737 |
| aten::argmax | 15 | 5155.676 | 5155.676 |
| void at::native::reduce_kernel<512, 1, at::native::ReduceOp<double, at::native::ArgMaxOps<double>, unsigned int, long, 4, 4> >(at::native::ReduceOp<double, at::native::ArgMaxOps<double>, unsigned int, long, 4, 4>) | 15 | 5155.676 | 5155.676 |
| aten::sum | 18 | 3643.263 | 3643.263 |
| void at::native::reduce_kernel<512, 1, at::native::ReduceOp<double, at::native::func_wrapper_t<double, at::native::sum_functor<double, double, double>::operator()(at::TensorIterator&)::{lambda(double, double)#1}>, unsigned int, double, 4, 4> >(at::native::ReduceOp<double, at::native::func_wrapper_t<double, at::native::sum_functor<double, double, double>::operator()(at::TensorIterator&)::{lambda(double, double)#1}>, unsigned int, double, 4, 4>) | 18 | 3643.263 | 3643.263 |
| aten::copy_ | 63 | 2339.01 | 2339.01 |
| Memcpy HtoD (Pageable -> Device) | 17 | 1788.561 | 1788.561 |
| void at::native::reduce_kernel<512, 1, at::native::ReduceOp<double, at::native::func_wrapper_t<double, at::native::MaxNanFunctor<double> >, unsigned int, double, 4, 4> >(at::native::ReduceOp<double, at::native::func_wrapper_t<double, at::native::MaxNanFunctor<double> >, unsigned int, double, 4, 4>) | 9 | 1539.259 | 1539.259 |
| aten::max | 7 | 1522.139 | 1522.139 |
| aten::pow | 23 | 1196.994 | 1196.994 |
| void at::native::vectorized_elementwise_kernel<2, at::native::(anonymous namespace)::pow_tensor_scalar_kernel_impl<double, double>(at::TensorIteratorBase&, double)::{lambda(double)#1}, std::array<char*, 2ul>, false>(int, at::native::(anonymous namespace)::pow_tensor_scalar_kernel_impl<double, double>(at::TensorIteratorBase&, double)::{lambda(double)#1}, std::array<char*, 2ul>) | 22 | 1193.41 | 1193.41 |
| aten::sub | 21 | 1045.957 | 1045.957 |

### m=100000, cpu: PASS, wall=0.1540783 s

| operation | count | self us | total us |
|---|---|---|---|
| aten::pow | 23 | 39967.154 | 40025.668 |
| aten::sub | 21 | 25664.299 | 25664.299 |
| aten::sum | 18 | 19668.857 | 21448.706 |
| aten::mul | 43 | 15450.163 | 15477.284 |
| aten::copy_ | 62 | 9349.08 | 9349.08 |
| aten::linalg_solve_triangular | 6 | 8536.446 | 16851.761 |
| aten::addmv_ | 10 | 6327.435 | 6327.435 |
| aten::abs | 10 | 3829.747 | 7635.525 |
| aten::argmax | 15 | 3398.388 | 3489.903 |
| aten::ne | 4 | 2283.948 | 2290.873 |
| aten::eq | 3 | 2257.111 | 2257.111 |
| aten::fill_ | 36 | 1844.255 | 1844.255 |
| aten::nonzero | 6 | 1434.872 | 1466.606 |
| aten::gt | 12 | 927.408 | 1029.702 |
| aten::all | 2 | 763.471 | 773.807 |

### m=1000000, cuda: ERROR, wall=NOT_RUN s

| operation | count | self us | total us |
|---|---|---|---|

### m=1000000, cpu: PASS, wall=2.68323685 s

| operation | count | self us | total us |
|---|---|---|---|
| aten::pow | 23 | 746933.012 | 747083.223 |
| aten::sub | 21 | 468848.517 | 468848.517 |
| aten::mul | 43 | 398119.031 | 398151.039 |
| aten::copy_ | 62 | 255750.94 | 255750.94 |
| aten::sum | 18 | 221500.995 | 243816.619 |
| aten::linalg_solve_triangular | 6 | 99928.747 | 319313.149 |
| aten::addmv_ | 10 | 95518.46 | 95518.46 |
| aten::abs | 10 | 38112.808 | 75135.499 |
| aten::argmax | 15 | 33524.366 | 33704.591 |
| aten::ne | 4 | 23668.152 | 23683.755 |
| aten::eq | 3 | 23576.129 | 23576.129 |
| aten::fill_ | 36 | 23242.807 | 23242.807 |
| aten::nonzero | 6 | 14050.907 | 14132.13 |
| aten::all | 2 | 8209.878 | 8229.563 |
| aten::gt | 12 | 8103.373 | 8276.249 |

## Prior host-2 checkpoint

`host2_checkpoint.json` is the #695 host-2 local scratch/progress.json copied byte-for-byte. Its top-level status PASS was inherited from the checkpoint format and does not mean the task completed: CUDA m=10^6 k=0 seeds 0–2 PASS, k=200 seeds 0–1 TIMEOUT; remaining calls NOT_RUN (not present in this partial checkpoint). Host 1 (#698), host 2 (this checkpoint), and the T4 host in this run remain separate. Host 2 uses library SHA 41afec8, not this run's 34aa9a0.

## Validation

Required independent check: `python reports/w21-approx-profile-gpu/rescore.py`, dense slogdet and dense solve across all candidates, relative errors ≤1e-9 for every PASS k=5 call at m=10^6 including profiles. CPU/CUDA differences are reported as-is without an agreement pass criterion. Final-SHA CI remains required; pending at this BLOCKED handoff, with no acceptance claimed. Native Windows cannot execute the inherited driver because resource is Linux-only; the real Colab calls validate its Linux execution. Ponytail skill applied: no production change or unrelated test suite.

next change to try: ask the Architect for a bounded CUDA profile of `aten::linalg_solve_triangular` / its underlying solve kernels (dominant at m=10^5) that can avoid the signal-9 termination at m=10^6; CPU m=10^6 is dominated by `aten::pow`. The CUDA m=10^6 dominant operation is NOT_RUN, so this is a diagnostic proposal, not an observed conclusion.
