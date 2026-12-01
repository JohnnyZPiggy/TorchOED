# W21 triangular-solve isolation (#705): BLOCKED

Library/base `bd6cf9c38cccb88f7c6e1e98e512c542a5511c79`; exact driver SHA in results.json. Frozen CPU-generated quadratic F, p=10, float64; F transfer excluded, M=FᵀF/m, L=chol(M). Each form has one untimed warm-up and three synchronized repeats. Per-call median is the median of repeats; tables aggregate those medians over five seeds. No production change, extra form, chunking, held-out run, or tuning.

Forms: (a) left triangular solve with F.mT; (b) same with contiguous RHS (copy timed); (c) right triangular solve on F with L.mT; (d) inverse of 10×10 L plus GEMM. Sum/max/argmax and repeats are in results.json. Kernel-count calls use only (a), seed 0, m≤400000, one unprofiled call then one profiled call.

Observed device: {'nvidia_smi': [{'name': 'Tesla T4', 'memory_total_mib': 15360, 'driver_version': '580.82.07'}], 'torch': {'status': 'AVAILABLE', 'version': '2.14.1+cu130', 'cuda': '13.0', 'name': 'Tesla T4', 'capability': [7, 5]}}. Environment: {'torch': '2.14.1+cu130', 'cuda': '13.0', 'python': '3.13.16 (main, Oct  1 2026, 15:40:24) [GCC 13.3.0]'}; host RAM 13605818368 bytes. Threads and peak GPU/RSS memory recorded per call.

Budgets: science 3000 s, allocation 3600 s including cleanup, 300 s/call; task ceiling 2 CU. Conservative UTC hard deadline: 2026-12-01 16:30. Pinned controller preflight PASS; controller and assignment checked after each wait with checkpoints downloaded. Allocation attempts and cleanup readbacks are in runtime.json and cleanup.json.

Call counts including warm-up: {'PASS': 18, 'NOT_RUN': 26}. Required independent CPU float64 trace identity / dense solve: {'PASS': 72, 'FAIL': 0}; environment {'torch': '2.15.0+cpu', 'python': '3.14.6 | packaged by Anaconda, Inc. | (main, Jul  9 2026, 14:29:05) [MSC v.1942 64 bit (AMD64)]', 'threads': 8, 'dtype': 'float64', 'device': 'cpu'}.

CU task displayed balance delta 0.00 (billing may lag; not zero actual consumption); December approximately 0.21 (includes earlier connectivity probe and #702); 0.01-CU display precision. Cleanup PASS; fresh final readback recorded in cleanup.json. CI and final SHA in PR handoff.

The GPU controller was deliberately interrupted and its assignment explicitly stopped when the concurrent code-lane full local regression check emitted a failure, following the Scientist BLOCKED/FAIL stop rule. The failure later resolved to an environment mismatch: tests/test_smoke.py expected installed package metadata to match source, but the reused local venv still had torchoed 0.9.0 metadata while source was 0.10.0. No GPU measurement failed. This partial checkpoint has 18 PASS calls (one warm-up and 17 measured), 26 NOT_RUN calls. The CPU cells, m=10^6 results and all profiles were not reached; no claim of completing #705.

## Form timings

| device | form | m | seeds | median s | min–max s |
|---|---|---|---|---|---|
| cuda | a | 100000 | 5/5 | 0.00190246 | 0.001488689–0.001976143 |
| cuda | b | 100000 | 5/5 | 0.002146014 | 0.00176045–0.002213033 |
| cuda | c | 100000 | 5/5 | 0.001962235 | 0.001634332–0.002084162 |
| cuda | d | 100000 | 5/5 | 0.002374289 | 0.001921258–0.002554452 |
| cuda | a | 200000 | 5/5 | 0.003177033 | 0.00300522–0.004630532 |
| cuda | b | 200000 | 5/5 | 0.003772186 | 0.00357116–0.005224811 |
| cuda | c | 200000 | 5/5 | 0.003461856 | 0.003307113–0.004787703 |
| cuda | d | 200000 | 5/5 | 0.003853238 | 0.003629716–0.005654634 |
| cuda | a | 400000 | 5/5 | 0.006484761 | 0.005969645–0.00916722 |
| cuda | b | 400000 | 5/5 | 0.007665735 | 0.007118551–0.010354539 |
| cuda | c | 400000 | 5/5 | 0.007001429 | 0.006492688–0.009449911 |
| cuda | d | 400000 | 5/5 | 0.007666269 | 0.007014949–0.010972874 |
| cuda | a | 600000 | 2/5 | 6.40628051 | 6.06918487–6.74337614 |
| cuda | b | 600000 | 2/5 | 6.36685179 | 6.0447164–6.68898718 |
| cuda | c | 600000 | 2/5 | 0.0067880645 | 0.006779026–0.006797103 |
| cuda | d | 600000 | 2/5 | 0.006387176 | 0.006346206–0.006428146 |
| cuda | a | 800000 | 0/5 | NOT_RUN | NOT_RUN–NOT_RUN |
| cuda | b | 800000 | 0/5 | NOT_RUN | NOT_RUN–NOT_RUN |
| cuda | c | 800000 | 0/5 | NOT_RUN | NOT_RUN–NOT_RUN |
| cuda | d | 800000 | 0/5 | NOT_RUN | NOT_RUN–NOT_RUN |
| cuda | a | 1000000 | 0/5 | NOT_RUN | NOT_RUN–NOT_RUN |
| cuda | b | 1000000 | 0/5 | NOT_RUN | NOT_RUN–NOT_RUN |
| cuda | c | 1000000 | 0/5 | NOT_RUN | NOT_RUN–NOT_RUN |
| cuda | d | 1000000 | 0/5 | NOT_RUN | NOT_RUN–NOT_RUN |
| cpu | a | 100000 | 0/5 | NOT_RUN | NOT_RUN–NOT_RUN |
| cpu | b | 100000 | 0/5 | NOT_RUN | NOT_RUN–NOT_RUN |
| cpu | c | 100000 | 0/5 | NOT_RUN | NOT_RUN–NOT_RUN |
| cpu | d | 100000 | 0/5 | NOT_RUN | NOT_RUN–NOT_RUN |
| cpu | a | 1000000 | 0/5 | NOT_RUN | NOT_RUN–NOT_RUN |
| cpu | b | 1000000 | 0/5 | NOT_RUN | NOT_RUN–NOT_RUN |
| cpu | c | 1000000 | 0/5 | NOT_RUN | NOT_RUN–NOT_RUN |
| cpu | d | 1000000 | 0/5 | NOT_RUN | NOT_RUN–NOT_RUN |

## Scaling and device ratios

| device | form | t(10^6)/t(10^5) |
|---|---|---|
| cuda | a | NOT_RUN |
| cuda | b | NOT_RUN |
| cuda | c | NOT_RUN |
| cuda | d | NOT_RUN |
| cpu | a | NOT_RUN |
| cpu | b | NOT_RUN |
| cpu | c | NOT_RUN |
| cpu | d | NOT_RUN |

| m | form | CUDA/CPU seconds |
|---|---|---|
| 100000 | a | NOT_RUN |
| 100000 | b | NOT_RUN |
| 100000 | c | NOT_RUN |
| 100000 | d | NOT_RUN |
| 1000000 | a | NOT_RUN |
| 1000000 | b | NOT_RUN |
| 1000000 | c | NOT_RUN |
| 1000000 | d | NOT_RUN |

## Kernel counts

Count is the number of CUDA-device events in prof.events(); top five CUDA kernels are ranked by self_device_time_total, in microseconds. Profile times include only (a), not the other forms.

### m=100000: NOT_RUN, CUDA kernel events=None

| kernel | count | self us |
|---|---|---|

### m=200000: NOT_RUN, CUDA kernel events=None

| kernel | count | self us |
|---|---|---|

### m=400000: NOT_RUN, CUDA kernel events=None

| kernel | count | self us |
|---|---|---|

## Required checks

`python reports/w21-trsm-gpu/rescore.py` imports no TorchOED code. Every PASS form is checked against Σd=m·p to relative 1e-9. For seed 0 at each m, independent dense torch.linalg.solve checks max(d) to relative 1e-9 and argmax, accepting a relative tie within 1e-12. Failures, if any, are retained; CI must be green on final SHA. Timings and ratios are observations, not correctness thresholds.

next change to try: after an Architect ruling, complete the remaining frozen measurements to identify the fastest form at m=10^6 (currently NOT_RUN). At m=600000, observed forms (c)/(d) take about 0.006–0.007 s whereas (a)/(b) take about 6–7 s. The first measured per-column >10× threshold for (a) is m=600000; no production fix or tuning was made.
