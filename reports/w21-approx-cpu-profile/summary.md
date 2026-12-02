# Four bounded approximate-design CPU profiles (#733)

Numerical source/base `5d3c0e4e28f6fe326ed9a0b224abed01c31f5115`. Four fixed cases only: CPU float64, one torch thread, seed0, quadratic features (1,x,y,z,xy,xz,yz,xÂ²,yÂ²,zÂ²) from three uniform factors; m=10000/100000, criterion D/A, max_iter200 and default tol1e-9. Features are generated outside the profiler. Each fresh child has an1800-second cap.

Execution: `$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:PYTHONPATH='src'; python reports/w21-approx-cpu-profile/profile.py`. Exact interpreter command, UTC and pre-child CPU load are in every result row. Environment: {"python": "3.14.6 | packaged by Anaconda, Inc. | (main, Jul  9 2026, 14:29:05) [MSC v.1942 64 bit (AMD64)]", "torch": "2.15.0+cpu", "platform": "Windows-11-10.0.26300-SP0", "threads": 1, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}. Windows CIM records AMD Ryzen7 4800H,8 cores/16 logical processors.

torch.profiler records CPU activity with profile_memory=True. Wall time includes profiler and lazy-initialization overhead; summed operator self CPU time excludes Python/unrecorded time. These are profiled operator distributions, not unprofiled performance estimates. All cases spend200 updates and remain partial; certificates are recorded as observed.

Memory: PeakWorkingSetSize is the process-wide high-water RSS read after profiling, including Python/torch imports, feature generation, profiling and its records. Operator self_net_bytes aggregates allocations minus frees per key across the profile; it is not a live tensor-memory peak. Retained [memory] entries account for frees. No large traces were exported.

## Share definitions

Each group sums only the self CPU microseconds of the exact operator keys below, divided by the sum over all recorded operator keys. Groups are disjoint; unlisted keys form the remainder. Inclusive parent/child CPU times are not added.
- solve: aten::linalg_cholesky, aten::linalg_cholesky_ex, aten::cholesky_inverse, aten::linalg_solve_triangular, aten::_linalg_check_errors, aten::linalg_solve, aten::linalg_solve_ex, aten::_linalg_solve_ex, aten::linalg_lu_factor_ex, aten::linalg_lu_solve
- matmul: aten::mm, aten::mv, aten::addmv_, aten::matmul, aten::bmm, aten::dot, aten::outer
- reduction: aten::sum, aten::max, aten::min, aten::argmax, aten::argmin, aten::all, aten::any

| m | criterion | iterations | value | certificate | load before % | profiled wall s | self CPU s | solve % | matmul % | reduction % | process-wide peak RSS bytes |
|---|---|---|---|---|---|---|---|---|---|---|
| 10000 | D | 200 | -8.402054672965898 | 0.9962191204780017 | 16 | 4.091223199968226 | 0.15069080000000057 | 0.8855218765843472 | 15.869250146657796 | 15.86188406989687 | 846106624 |
| 10000 | A | 200 | -32.73258820209482 | 0.9903801112941717 | 23 | 3.203559999994468 | 0.3717711999999978 | 10.580835739831397 | 23.930982281575623 | 23.69718256820344 | 731803648 |
| 100000 | D | 200 | -7.956237646544944 | 0.9959963561041869 | 1 | 3.9357429000083357 | 0.937773899999999 | 1.1240449323659347 | 39.06402172208042 | 15.17917058685518 | 871297024 |
| 100000 | A | 200 | -31.32237998100301 | 0.981464044521024 | 17 | 7.862380100006703 | 4.345999999999998 | 10.232434422457844 | 22.35797054762971 | 19.696619880349733 | 748146688 |

## Top10: D, m=10000

| operator | calls | self CPU us | share % | self net bytes |
|---|---|---|---|---|
| aten::addmv_ | 1006 | 15302.599999999893 | 10.154966328402155 | 0 |
| aten::mul | 3228 | 10331.999999999749 | 6.856423882546054 | 40765357 |
| aten::argmax | 210 | 8487.499999999838 | 5.632394280208086 | 1680 |
| aten::sum | 609 | 8206.700000000112 | 5.446052446466593 | -30435088 |
| aten::gt | 994 | 6791.200000000219 | 4.506711756789527 | 2007585 |
| aten::sub | 1607 | 6265.400000000214 | 4.157785345887201 | 40327168 |
| aten::nonzero | 201 | 6248.300000000021 | 4.146437606011778 | 40752 |
| aten::pow | 617 | 6219.499999999585 | 4.1273256230636255 | 44801680 |
| aten::copy_ | 2031 | 6205.39999999964 | 4.1179687147454365 | 0 |
| aten::select | 2840 | 6191.7000000001935 | 4.108877250635188 | 0 |

## Top10: A, m=10000

| operator | calls | self CPU us | share % | self net bytes |
|---|---|---|---|---|
| aten::mm | 402 | 84800.6000000007 | 22.809889523449158 | 160960800 |
| aten::sum | 615 | 74877.30000000025 | 20.1406940612938 | 33041616 |
| aten::copy_ | 2016 | 36848.90000000096 | 9.911714516885972 | 0 |
| aten::linalg_solve_triangular | 402 | 35609.999999999854 | 9.57847192036394 | 0 |
| aten::pow | 1015 | 32047.100000000122 | 8.620113661305746 | 330564080 |
| aten::select | 4040 | 9481.100000002562 | 2.5502513373824054 | 0 |
| aten::argmax | 210 | 8705.100000000002 | 2.3415208063454225 | 1680 |
| aten::index | 602 | 7299.799999999623 | 1.9635194980137423 | 549256 |
| aten::mul | 1827 | 6688.300000000541 | 1.7990366117656722 | 8570909 |
| aten::nonzero | 201 | 6485.599999999782 | 1.7445138300115288 | 45792 |

## Top10: D, m=100000

| operator | calls | self CPU us | share % | self net bytes |
|---|---|---|---|---|
| aten::addmv_ | 1006 | 352748.6000000014 | 37.61552758079551 | 0 |
| aten::argmax | 210 | 70159.49999999857 | 7.48149420665244 | 1680 |
| aten::pow | 617 | 61847.200000001256 | 6.595107839960284 | 448001680 |
| aten::copy_ | 2031 | 56138.90000000118 | 5.9864003466082005 | 0 |
| aten::nonzero | 201 | 49245.400000000634 | 5.251308444391626 | 42144 |
| aten::sum | 609 | 45680.30000000319 | 4.8711421804342425 | -304036456 |
| aten::ge | 396 | 45439.10000000124 | 4.845421694931079 | 39600000 |
| aten::sub | 1607 | 43849.699999997494 | 4.675935212101503 | 400327168 |
| aten::mul | 3228 | 33817.900000003596 | 3.606189082464721 | 401665597 |
| aten::gt | 994 | 29699.49999999923 | 3.167021389697373 | 20097585 |

## Top10: A, m=100000

| operator | calls | self CPU us | share % | self net bytes |
|---|---|---|---|---|
| aten::copy_ | 2016 | 1150014.2999999996 | 26.461442705936495 | 0 |
| aten::mm | 402 | 953901.4999999944 | 21.9489530602852 | 1608160800 |
| aten::sum | 615 | 767559.6000000009 | 17.661288541187325 | 330401616 |
| aten::pow | 1015 | 671096.7000000058 | 15.441709618039717 | 3304164080 |
| aten::linalg_solve_triangular | 402 | 440059.00000001123 | 10.125609756097823 | 0 |
| aten::argmax | 210 | 72580.2000000053 | 1.6700460193282403 | 1680 |
| aten::nonzero | 201 | 49637.09999999085 | 1.1421329958580506 | 45192 |
| aten::fill_ | 1233 | 36000.90000000491 | 0.828368614818337 | 0 |
| aten::gt | 402 | 29220.800000003903 | 0.6723607915325337 | 20096993 |
| aten::sub | 1011 | 24810.999999996708 | 0.57089277496541 | 80008800 |

## Measured next optimization

At m=100000, D spends39.06% of recorded self CPU time in the named matmul group (addmv_ alone37.62%),15.18% in reductions and1.12% in the named solve group. A spends26.46% in copy_,21.95% in mm,17.66% in sum,15.44% in pow and10.13% in linalg_solve_triangular.

A concrete next candidate is a torch-native rowwise contraction for the A sensitivity squared norms, avoiding full squared-matrix temporaries. This targets pow+sum,33.10% of the observed A self CPU time at1e5. It is a supported hypothesis for a scoped optimization with dense sensitivity verification and repeated timing, not a measured speedup. The26.46% copy_ share is retained, but this operator-level profile does not attribute each copy to a specific call site. No implementation is made here.

## Harness repair and limits

Initial profile.py shadowed stdlib profile and recursively ran a case, causing duplicate JSON and contaminated profiles. Corrected sys.path before importing torch; discarded attempts retained in task scratch. Only the four clean frozen cases are reported; no numerical change.
The discarded shadowed-output attempt is retained in task-owned scratch; it is excluded from the four reported profiles. The final44-line script removes its own required report directory from sys.path before importing torch and parses one complete JSON result per child. All final child exit codes are0; warnings and Kineto diagnostics are retained in results.json. No numerical input, tolerance, library or test was changed. Load varied1â€“23%; no thread tuning, baseline rerun, held-out read or extra numerical cases.
