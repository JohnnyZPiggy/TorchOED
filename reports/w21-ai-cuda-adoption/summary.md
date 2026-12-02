# W21 source-level A/I CUDA adoption (#822)

Status: PASS; 90/90 public calls and 30/30 CUDA quality comparisons PASS. Existing CUDA fixtures: PASS (5 passed, 19 deselected).
Baseline `2582ec39947adb6cf737363a87e579e6903d3b28`; candidate `d09b87a483107d9259193428953fcc8265c577f9` (accepted squash `17fbc275e7f0bfbca4d0947bc0fbdd365762cb5c`).
Executed adapter `0eacc942f52af8878753a66d85b89b3675718926`; actual isolated checkout SHAs match these source pins.

Tesla T4 15360 MiB; driver 580.82.07; Python 3.13.16; torch 2.14.1+cu130; CUDA 13.0; Intel Xeon 2.00 GHz, torch/inter-op/OMP/MKL threads=1.
One GPU allocation; identical CPU-generated float64 quadratic inputs, uniform starts, max_iter=200, tol=1e-9; one full call/path, alternating CUDA order; no repeats or warm-up curve.
Generation/transfers and common baseline CPU float64 scoring excluded from public-call timers. CUDA synchronized immediately before and after each call.

| m | criterion | baseline CPU median s | baseline CUDA median s | new CUDA median s | median paired CUDA old/new |
|---:|:---:|---:|---:|---:|---:|
| 10000 | A | 0.398808 | 0.358947 | 0.363549 | 0.916817 |
| 10000 | I | 0.380799 | 0.344515 | 0.372418 | 0.896101 |
| 100000 | A | 5.127694 | 1.572329 | 0.690236 | 2.306755 |
| 100000 | I | 4.486541 | 1.559686 | 0.778827 | 2.071096 |
| 1000000 | A | 94.823765 | 11.886454 | 4.660795 | 2.576458 |
| 1000000 | I | 94.735929 | 11.931610 | 4.657127 | 2.588492 |

Fresh CPU-scored old/new CUDA equality: rtol=atol=1e-10; max absolute errors {'positive_trace': 0.0, 'fresh_bound': 0.0}; max relative errors {'positive_trace': 0.0, 'fresh_bound': 0.0}.
Iterations [200]; fresh bounds range 0.157775798097–0.295502880461. These are partial 200-move results, not convergence or optimality claims.
Weight checks: all nonnegative=True; maximum |sum-1|=4.44e-16.
The m=10000 results are mixed or slower (especially I); no across-size speedup claim is supported.
Full-call old/new CUDA timing evidence applies only to this T4, these inputs/settings and equal partial quality; no pooling with other hosts or the earlier single-transfer trial.
Raw per-call times, load averages, setup/transfer/scoring times and fresh objectives/bounds are in results.json. GPU memory is allocator peak minus the live pre-call baseline; process RSS is cumulative, not per-call or CUDA memory.
Science 1229.258s; controller 1387.884s; deadline 2026-12-02 23:30 UTC; limits science1500s/allocation1800s/task2CU.
Observed rate 1.32 CU/hr; task displayed 0.49 CU/conservative 0.51; December displayed 2.80/conservative 3.01 CU (hard185/budget200). Balance 292.09 CU.
Colab runtime released: yes; authenticated readback 0 assignments, 0.00 CU/hr; explicit stop recorded. Task-owned scratch retained on D:.
Controller reports FAIL/DRIVER_FAILED because its redundant driver-exit download timed out; the earlier monitor independently captured remote exit 0 and all 90 final rows/30 comparisons. Both records are preserved; no rerun. This operational discrepancy remains explicit for review.
Next change to try: independent review of this fixed-source full-call evidence; no automatic rerun or new variant.
