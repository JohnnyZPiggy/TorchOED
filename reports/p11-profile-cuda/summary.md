# P11 same-host CUDA profile

Library SHA: `9a33efff05b6518919bef05f3baad8152969ffbf`. Frozen driver SHA: `4c28fa3589e4e9a03b358efdd5adba8ccd6fec3d`.
NVIDIA L4, driver 580.82.07, 23034 MiB.
Python 3.13.18, Torch 2.14.1+cu130, CUDA 13.0, 6 CPU threads. Task and month-to-date Colab readbacks are in the allocation log.

Run with the pinned SAE Colab controller and `profile_cuda.py`. Each timed CUDA region synchronizes before and after measured work. One bounded CPU+CUDA profiler repetition per path. Ratios use completed CPU and CUDA calls. Inspect their certificates before treating a ratio as equal-quality.

## Same-host timings

| Path | Shape | CUDA s / state | CPU s / state | CPU/CUDA | Peak CUDA bytes | CUDA / CPU quality |
|---|---|---:|---:|---:|---:|---|
| approximate:D:multiplicative:100000 | 100000 × 10 | 2.87769 | 7.55179 | 2.62425 | 3.4923e+07 | 0.999991 / 0.999991 |
| approximate:D:away:100000 | 100000 × 10 | 3.01362 | 2.24727 | 0.745706 | 4.45322e+07 | 0.999999 / 0.999999 |
| approximate:D:mirror:100000 | 100000 × 10 | 5.72374 | 7.24447 | 1.26569 | 3.57233e+07 | 0.260676 / 0.260676 |
| approximate:D:pdhg:100000 | 100000 × 10 | 3.88393 | 2.72435 | 0.70144 | 5.59058e+07 | 0.999999 / 0.999999 |
| approximate:A:multiplicative:100000 | 100000 × 10 | 3.40899 | 25.5906 | 7.50678 | 4.37253e+07 | 0.99964 / 0.99964 |
| approximate:A:away:100000 | 100000 × 10 | 4.10843 | 4.53401 | 1.10359 | 6.13376e+07 | 0.999908 / 0.999908 |
| approximate:A:mirror:100000 | 100000 × 10 | 11.8518 | 12.9161 | 1.0898 | 4.37258e+07 | 0.641067 / 0.641067 |
| approximate:A:pdhg:100000 | 100000 × 10 | 11.0982 | 9.01074 | 0.811908 | 7.19078e+07 | 0.999999 / 0.999999 |
| approximate:D:multiplicative:1000000 | 1000000 × 10 | 25.7725 | 100.583 | 3.90271 | 2.72522e+08 | 0.999982 / 0.999982 |
| approximate:D:away:1000000 | 1000000 × 10 | 7.0058 | 16.6641 | 2.37861 | 3.68531e+08 | 0.999996 / 0.999996 |
| approximate:D:mirror:1000000 | 1000000 × 10 | 29.327 | 74.1438 | 2.52817 | 2.80522e+08 | 0.217801 / 0.217801 |
| approximate:D:pdhg:1000000 | 1000000 × 10 | 69.6047 | 49.4719 | — | 4.72534e+08 | 1.31338 / 0.999999 |
| approximate:A:multiplicative:1000000 |  | NOT_RUN | NOT_RUN | — | — | — / — |
| approximate:A:away:1000000 |  | NOT_RUN | NOT_RUN | — | — | — / — |
| approximate:A:mirror:1000000 |  | NOT_RUN | NOT_RUN | — | — | — / — |
| approximate:A:pdhg:1000000 |  | NOT_RUN | NOT_RUN | — | — | — / — |
| exchange |  | NOT_RUN | NOT_RUN | — | — | — / — |
| maximin |  | NOT_RUN | NOT_RUN | — | — | — / — |
| sensor |  | NOT_RUN | NOT_RUN | — | — | — / — |
| subset |  | NOT_RUN | NOT_RUN | — | — | — / — |

## Measured hotspots (CUDA)

| Path | Gram | Factor/solve | Reduction | Top-k | Projection | Other | Scalar reads/iter |
|---|---:|---:|---:|---:|---:|---:|---:|
| approximate:D:multiplicative:100000 | 45.5% | 35.2% | 7.6% | 0.0% | 0.0% | 11.7% | 4.08 |
| approximate:D:away:100000 | 34.3% | 1.2% | 53.4% | 0.0% | 0.6% | 10.5% | 19.43 |
| approximate:D:mirror:100000 | 33.0% | 21.4% | 31.9% | 0.0% | 0.0% | 13.7% | 54.04 |
| approximate:D:pdhg:100000 | 93.5% | 2.3% | 1.8% | 0.5% | 0.0% | 1.8% | 8.36782 |
| approximate:A:multiplicative:100000 | 52.7% | 26.4% | 10.8% | 0.0% | 0.0% | 10.1% | 4.08 |
| approximate:A:away:100000 | 56.8% | 1.0% | 29.6% | 0.0% | 0.5% | 12.2% | 17.26 |
| approximate:A:mirror:100000 | 41.1% | 11.7% | 32.9% | 0.0% | 0.0% | 14.3% | 101.23 |
| approximate:A:pdhg:100000 | 93.5% | 2.2% | 1.4% | 0.4% | 0.0% | 2.5% | 10.14 |
| approximate:D:multiplicative:1000000 | 41.8% | 30.0% | 3.5% | 0.0% | 0.0% | 24.6% | 4.08 |
| approximate:D:away:1000000 | 70.7% | 3.6% | 9.9% | 0.0% | 0.4% | 15.4% | 19.37 |
| approximate:D:mirror:1000000 | 39.8% | 27.6% | 5.5% | 0.0% | 0.0% | 27.2% | 65.52 |

The ten highest self-CUDA-time kernels per profiled path are recorded with their names and times in `results.json`. The ATen map places sort/topk under top-k and cumsum/clamp under projection. CUDA kernel names containing gemm/gemv map to Gram; the remaining rules are in the driver. Scalar reads count both item and _local_scalar_dense events.

## Smokes and comparisons

- pykeops_cuda: PASS, measured call 0.300059 s, max absolute error 1.42109e-14.
- torch_compile_cuda: PASS, measured call 5.54452 s, max absolute error 0.
- torch_compile_cpu: PASS, measured call 17.7154 s, max absolute error 0.


The timed compile comparisons were NOT_RUN after the worker was killed (exit 137). The CPU and CUDA compile smoke checks had passed.

## Float32 search with float64 verification

| Path | State | Search s | Verification s | Verified bound |
|---|---|---:|---:|---:|
| approximate:D:multiplicative:100000 | PASS | 1.07418 | 0.00416694 | 0.999991 |
| approximate:D:away:100000 | NOT_RUN | — | — | — |
| approximate:D:mirror:100000 | NOT_RUN | — | — | — |
| approximate:D:pdhg:100000 | NOT_RUN | — | — | — |
| approximate:A:multiplicative:100000 | PASS | 1.14699 | 0.00363674 | 0.99964 |
| approximate:A:away:100000 | NOT_RUN | — | — | — |
| approximate:A:mirror:100000 | NOT_RUN | — | — | — |
| approximate:A:pdhg:100000 | NOT_RUN | — | — | — |
| approximate:D:multiplicative:1000000 | PASS | 3.82762 | 0.01961 | 0.999982 |
| approximate:D:away:1000000 | NOT_RUN | — | — | — |
| approximate:D:mirror:1000000 | NOT_RUN | — | — | — |
| approximate:D:pdhg:1000000 | NOT_RUN | — | — | — |
| approximate:A:multiplicative:1000000 | NOT_RUN | — | — | — |
| approximate:A:away:1000000 | NOT_RUN | — | — | — |
| approximate:A:mirror:1000000 | NOT_RUN | — | — | — |
| approximate:A:pdhg:1000000 | NOT_RUN | — | — | — |

The frozen smoke wrapper's wall_seconds field is evaluated before the callback. The displayed seconds fields come from measurements inside the callback.

Driver result: BLOCKED. The worker exited 137 during or immediately after profiling the million-candidate D-PDHG row. The cause of SIGKILL was not independently captured. The authenticated balance moved from 174.40 to 173.85 CU (0.55 displayed CU; December approximately 127.61 CU). The controller released the runtime and authenticated readback confirmed 0 assignments and 0.00 CU/hr. The raw download hash is in the allocation log.

Next change to try: measure D-PDHG with a smaller profiler trace and process memory telemetry before retrying the remaining paths.
