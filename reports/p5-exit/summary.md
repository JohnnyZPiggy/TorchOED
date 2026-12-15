# P5 exit — recorded CPU and CUDA evidence

This report consolidates committed measurements. The [data](curves.json) retains source statuses,
source rows and commit IDs. A null means the source omitted the field. PASS is the source's
measurement status and may accompany a bound below a requested target.

## Run environments

| Source | GPU on host | CPU | PyTorch | CUDA |
|---|---|---|---|---|
| [approx-curves-gpu](../p5-approx-curves-gpu/summary.md) | NVIDIA A100-SXM4-40GB | Intel(R) Xeon(R) CPU @ 2.20GHz | 2.14.1+cu130 | 13.0 |
| [approx-curves-gpu-run2](../p5-approx-curves-gpu-run2/summary.md) | NVIDIA L4 | Intel(R) Xeon(R) CPU @ 2.20GHz | 2.14.1+cu130 | 13.0 |
| [approx-curves-gpu-run3](../p5-approx-curves-gpu-run3/summary.md) | Tesla T4 | Intel(R) Xeon(R) CPU @ 2.00GHz | 2.14.1+cu130 | 13.0 |
| [approx-curves-gpu-run4](../p5-approx-curves-gpu-run4/summary.md) | Tesla T4 | Intel(R) Xeon(R) CPU @ 2.00GHz | 2.14.1+cu130 | 13.0 |
| [away-1e7-gpu](../p5-away-1e7-gpu/summary.md) | NVIDIA L4 | Intel(R) Xeon(R) CPU @ 2.20GHz | 2.14.1+cu130 | 13.0 |
| [multiplicative-gpu](../p5-multiplicative-gpu/summary.md) | Tesla T4 | Intel(R) Xeon(R) CPU @ 2.00GHz | 2.14.1+cu130 | 13.0 |
| [screen-gpu](../p5-screen-gpu/summary.md) | Tesla T4 | Intel(R) Xeon(R) CPU @ 2.00GHz | 2.14.1+cu130 | 13.0 |
| [screen-gpu-2](../p5-screen-gpu-2/summary.md) | NVIDIA L4 | Intel(R) Xeon(R) CPU @ 2.20GHz | 2.14.1+cu130 | 13.0 |
| [screen-gpu-3](https://github.com/JohnnyZPiggy/TorchOED/blob/3b8d4b95b499e2a5b0581e658f51ed9907a51d47/reports/p5-screen-gpu-3/summary.md) | NVIDIA L4 | Intel(R) Xeon(R) CPU @ 2.20GHz | 2.14.1+cu130 | 13.0 |
| [screen-gpu-3, run 3](https://github.com/JohnnyZPiggy/TorchOED/blob/3b8d4b95b499e2a5b0581e658f51ed9907a51d47/reports/p5-screen-gpu-3/summary.md) | Tesla T4 | — | 2.14.1+cu130 | 13.0 |
| [fp32-approx-gpu](../p5-fp32-approx-gpu/summary.md) | Tesla T4 | Intel(R) Xeon(R) CPU @ 2.00GHz | 2.14.1+cu130 | 13.0 |
| [fp32-approx-gpu/run7](../p5-fp32-approx-gpu/run7/summary.md) | NVIDIA L4 | Intel(R) Xeon(R) CPU @ 2.20GHz | 2.14.1+cu130 | 13.0 |
| [fp32-approx-gpu/run16](../p5-fp32-approx-gpu/run16/summary.md) | NVIDIA A100-SXM4-40GB | Intel(R) Xeon(R) CPU @ 2.20GHz | 2.14.1+cu130 | 13.0 |
| [e-optimal-gpu](../p5-e-optimal-gpu/summary.md) | NVIDIA L4 | Intel(R) Xeon(R) CPU @ 2.20GHz | 2.14.1+cu130 | 13.0 |
| [e-optimal-adaptive-gpu](../p5-e-optimal-adaptive-gpu/summary.md) | Tesla T4 | Intel(R) Xeon(R) CPU @ 2.00GHz | 2.14.1+cu130 | 13.0 |
| [e-optimal-entropic-gpu](../p5-e-optimal-entropic-gpu/summary.md) | NVIDIA L4 | Intel(R) Xeon(R) CPU @ 2.20GHz | 2.14.1+cu130 | 13.0 |
| [e-optimal-cpu](../p5-e-optimal-cpu/summary.md) | — | AMD Ryzen 7 4800H with Radeon Graphics | 2.15.0+cpu | — |

## Same-host D and A curves

Seconds are CPU / CUDA, grouped by source, criterion, candidate count and screening interval.
Each entry is labeled by seed. The tables require both timings from the same allocation,
the same settings and source PASS rows. A dash marks no qualifying pair. CUDA-only
measurements, including at 10⁷, remain in [curves.json](curves.json). The first two screening
reports specify criterion D in their summaries; their JSON rows omit it.

### Pairwise

| Criterion | Candidates | Solver / screen interval | Source | Seed: CPU / CUDA seconds |
|---|---:|---|---|---|
| A | 10,000 | pairwise / 0 | [approx-curves-gpu](../p5-approx-curves-gpu/summary.md) | 0: 5.92863 / 8.1563<br>1: 4.43357 / 3.9307<br>2: 5.69638 / 10.0233<br>3: 1.96 / 3.61619<br>4: 2.54408 / 4.40078 |
| A | 100,000 | pairwise / 0 | [approx-curves-gpu](../p5-approx-curves-gpu/summary.md) | 0: 21.3239 / 7.86112<br>1: 18.1889 / 6.13113<br>2: 31.0118 / 11.1136<br>3: 13.5508 / 4.86067<br>4: 6.68175 / 2.71404 |
| A | 100,000 | pairwise / 0 | [approx-curves-gpu-run2](../p5-approx-curves-gpu-run2/summary.md) | 0: 25.2215 / 11.5594<br>1: 19.8777 / 8.49775<br>2: 34.8952 / 15.3909<br>3: 15.34 / 6.77963<br>4: 9.5143 / 3.77971 |
| A | 1,000,000 | pairwise / 0 | [approx-curves-gpu](../p5-approx-curves-gpu/summary.md) | 0: 168.632 / 5.22737<br>1: 135.499 / 4.20307<br>2: 435.479 / 13.4606<br>3: 312.697 / 9.57431<br>4: 135.711 / 3.89382 |
| A | 1,000,000 | pairwise / 0 | [approx-curves-gpu-run2](../p5-approx-curves-gpu-run2/summary.md) | 0: 177.503 / 29.3812<br>1: 143.047 / 23.69<br>2: 465.326 / 75.6208<br>3: 332.911 / 54.014<br>4: 120.569 / 19.8076 |
| D | 10,000 | pairwise / 0 | [approx-curves-gpu](../p5-approx-curves-gpu/summary.md) | 0: 0.765841 / 1.78095<br>1: 0.587617 / 1.0509<br>2: 1.65232 / 2.95086<br>3: 1.46904 / 1.88458<br>4: 1.67588 / 2.93202 |
| D | 100,000 | pairwise / 0 | [approx-curves-gpu](../p5-approx-curves-gpu/summary.md) | 0: 3.74201 / 2.03022<br>1: 4.11413 / 1.73824<br>2: 3.4101 / 2.94624<br>3: 2.77224 / 1.87369<br>4: 4.96066 / 2.50217 |
| D | 1,000,000 | pairwise / 0 | [approx-curves-gpu](../p5-approx-curves-gpu/summary.md) | 0: 14.7096 / 1.79008<br>1: 15.1623 / 1.80151<br>2: 20.8944 / 2.42418<br>3: 18.5415 / 1.96006<br>4: 16.336 / 1.55069 |
| D | 10,000,000 | — | — | — |
| A | 10,000,000 | — | — | — |

### Away

| Criterion | Candidates | Solver / screen interval | Source | Seed: CPU / CUDA seconds |
|---|---:|---|---|---|
| A | 10,000 | away / 0 | [approx-curves-gpu](../p5-approx-curves-gpu/summary.md) | 0: 7.71938 / 8.88219<br>1: 3.42076 / 4.0582<br>2: 12.2497 / 12.1971<br>3: 5.37751 / 3.98963<br>4: 3.83445 / 4.46908 |
| A | 100,000 | away / 0 | [approx-curves-gpu](../p5-approx-curves-gpu/summary.md) | 0: 35.3368 / 6.98098<br>1: 33.4346 / 6.33083<br>2: 81.5655 / 15.4223<br>3: 27.1066 / 5.38623<br>4: 16.7685 / 2.95461 |
| A | 100,000 | away / 0 | [approx-curves-gpu-run2](../p5-approx-curves-gpu-run2/summary.md) | 0: 37.4119 / 12.9631<br>1: 30.269 / 11.7337<br>2: 82.4253 / 29.1999<br>3: 27.6381 / 10.0089<br>4: 14.8757 / 5.50823 |
| A | 1,000,000 | away / 0 | [approx-curves-gpu](../p5-approx-curves-gpu/summary.md) | 0: 325.811 / 10.4145<br>1: 211.221 / 6.76582<br>2: 768.199 / 24.6083<br>3: 533.465 / 16.9007<br>4: 251.862 / 7.55428 |
| A | 1,000,000 | away / 0 | [approx-curves-gpu-run2](../p5-approx-curves-gpu-run2/summary.md) | 0: 312.093 / 34.7122<br>1: 200.386 / 22.4887<br>2: 738.371 / 81.7379<br>3: 512.629 / 56.3135<br>4: 201.53 / 22.3526 |
| A | 1,000,000 | away / 0 | [away-1e7-gpu](../p5-away-1e7-gpu/summary.md) | 0: 297.685 / 33.6083 |
| D | 10,000 | away / 0 | [approx-curves-gpu](../p5-approx-curves-gpu/summary.md) | 0: 0.852339 / 1.42172<br>1: 0.867862 / 1.44154<br>2: 2.66037 / 4.39332<br>3: 3.62441 / 2.94943<br>4: 3.9726 / 4.53933 |
| D | 10,000 | away / 0 | [multiplicative-gpu](../p5-multiplicative-gpu/summary.md) | 0: 0.943171 / 1.59243<br>1: 2.66325 / 1.60193<br>2: 4.35984 / 4.5002 |
| D | 100,000 | away / 0 | [approx-curves-gpu](../p5-approx-curves-gpu/summary.md) | 0: 4.05299 / 3.02255<br>1: 3.53082 / 2.67748<br>2: 3.1723 / 2.68095<br>3: 5.68723 / 3.02409<br>4: 5.0099 / 3.80874 |
| D | 100,000 | away / 0 | [multiplicative-gpu](../p5-multiplicative-gpu/summary.md) | 0: 9.03121 / 4.25067<br>1: 6.18041 / 3.79963<br>2: 8.35849 / 3.84149 |
| D | 1,000,000 | away / 0 | [approx-curves-gpu](../p5-approx-curves-gpu/summary.md) | 0: 23.8484 / 2.60598<br>1: 17.5865 / 2.0059<br>2: 29.8672 / 3.14192<br>3: 27.9031 / 3.05472<br>4: 20.8185 / 2.32998 |
| D | 1,000,000 | away / 0 | [away-1e7-gpu](../p5-away-1e7-gpu/summary.md) | 0: 19.8783 / 6.82785 |
| D | 1,000,000 | away / 0 | [multiplicative-gpu](../p5-multiplicative-gpu/summary.md) | 0: 72.679 / 10.8958 |
| D | 10,000,000 | — | — | — |
| A | 10,000,000 | — | — | — |

### Multiplicative

| Criterion | Candidates | Solver / screen interval | Source | Seed: CPU / CUDA seconds |
|---|---:|---|---|---|
| A | 10,000 | multiplicative / 0 | [multiplicative-gpu](../p5-multiplicative-gpu/summary.md) | 0: 77.3015 / 8.55923<br>1: 62.3952 / 6.96618<br>2: 139.327 / 14.2017 |
| D | 10,000 | multiplicative / 0 | [multiplicative-gpu](../p5-multiplicative-gpu/summary.md) | 0: 2.92379 / 2.51928<br>1: 6.09645 / 2.55138<br>2: 21.9799 / 7.46896 |
| D | 100,000 | multiplicative / 0 | [multiplicative-gpu](../p5-multiplicative-gpu/summary.md) | 0: 341.899 / 105.319<br>1: 80.9927 / 25.4622<br>2: 135.61 / 41.95 |
| D | 1,000,000 | multiplicative / 0 | [multiplicative-gpu](../p5-multiplicative-gpu/summary.md) | 1: 561.997 / 110.299 |
| D | 1,000,000 | multiplicative / 0 | [screen-gpu](../p5-screen-gpu/summary.md) | 0: 1009.68 / 198.811<br>1: 566.102 / 111.138<br>2: 728.063 / 141.651 |
| D | 10,000,000 | — | — | — |
| A | 100,000 | — | — | — |
| A | 1,000,000 | — | — | — |
| A | 10,000,000 | — | — | — |

### Mirror

| Criterion | Candidates | Solver / screen interval | Source | Seed: CPU / CUDA seconds |
|---|---:|---|---|---|
| D | 10,000 | — | — | — |
| D | 100,000 | — | — | — |
| D | 1,000,000 | — | — | — |
| D | 10,000,000 | — | — | — |
| A | 10,000 | — | — | — |
| A | 100,000 | — | — | — |
| A | 1,000,000 | — | — | — |
| A | 10,000,000 | — | — | — |

### Screened

| Criterion | Candidates | Solver / screen interval | Source | Seed: CPU / CUDA seconds |
|---|---:|---|---|---|
| D | 1,000,000 | away / 10 | [screen-gpu-2](../p5-screen-gpu-2/summary.md) | 0: 1.75044 / 13.3947 |
| D | 1,000,000 | away / 10 | [screen-gpu-3, run 2](https://github.com/JohnnyZPiggy/TorchOED/blob/3b8d4b95b499e2a5b0581e658f51ed9907a51d47/reports/p5-screen-gpu-3/summary.md) | 0: 1.77276 / 12.7775 |
| D | 1,000,000 | multiplicative / 10 | [screen-gpu-2](../p5-screen-gpu-2/summary.md) | 0: 1.82777 / 20.982 |
| D | 1,000,000 | multiplicative / 10 | [screen-gpu-3, run 2](https://github.com/JohnnyZPiggy/TorchOED/blob/3b8d4b95b499e2a5b0581e658f51ed9907a51d47/reports/p5-screen-gpu-3/summary.md) | 0: 1.74522 / 19.9827 |
| D | 10,000 | — | — | — |
| D | 100,000 | — | — | — |
| D | 10,000,000 | — | — | — |
| A | 10,000 | — | — | — |
| A | 100,000 | — | — | — |
| A | 1,000,000 | — | — | — |
| A | 10,000,000 | — | — | — |


## Agreement with the float64 CPU path

The [source comparison records](curves.json) preserve tolerances, recorded verdicts and
numeric discrepancies where provided. Solver tolerances below describe termination
criteria. Where a report gives only a discrepancy, the table leaves the comparison verdict open.

| Evidence | Stated threshold or observed discrepancy | Source verdict |
|---|---|---|
| [A100 approximate curves](../p5-approx-curves-gpu/summary.md) | Bound ≥ 1 − 1e-6. Maximum relative CPU/CUDA value difference 5.479e-12. | All 120 completed rows met the bound. |
| [L4 approximate curves](../p5-approx-curves-gpu-run2/summary.md) | Bound ≥ 1 − 1e-6. Maximum relative CPU/CUDA value difference 1.587e-14 over 20 pairs. | All 43 PASS rows met the bound. |
| [T4 run 3](../p5-approx-curves-gpu-run3/summary.md) and [run 4](../p5-approx-curves-gpu-run4/summary.md) | Bound ≥ 1 − 1e-6. CUDA method-to-method value differences are recorded separately. | Run 3: 6/6 PASS rows met the bound. Run 4: 3/3. CPU comparisons absent. |
| [L4 away-step](../p5-away-1e7-gpu/summary.md) | Solver tolerance 1e-6. At 10⁶, absolute certificate difference ≤ 6.66e-15 and relative value difference ≤ 6.88e-15. | All three CPU/CUDA comparisons had equal iteration counts. |
| [T4 multiplicative](../p5-multiplicative-gpu/summary.md) | Maximum absolute CPU/CUDA certificate difference 3.33e-16 for multiplicative, 3.33e-15 for away. | Numeric discrepancies recorded. |
| [T4 screening](../p5-screen-gpu/summary.md) and [L4 screening](../p5-screen-gpu-2/summary.md) | Solver tolerance 1e-6. L4 screened vs unscreened rule is absolute value difference ≤ 1e-8 and bound ≥ 1 − 1e-6. CPU/CUDA weight, value and certificate comparisons are in each source. | L4: all eight screened/unscreened pairs passed; T4 screened rows hit the element-budget error. |
| [A/D screening and mirror](https://github.com/JohnnyZPiggy/TorchOED/blob/3b8d4b95b499e2a5b0581e658f51ed9907a51d47/reports/p5-screen-gpu-3/summary.md) | The report preserves relative value differences and original PASS flags for the recorded device and screening comparisons. | All eleven recorded comparisons passed. The T4 D mirror row completed with bound 0.2242042580407556. |
| [E CPU](../p5-e-optimal-cpu/summary.md), [E CUDA](../p5-e-optimal-gpu/summary.md), [adaptive](../p5-e-optimal-adaptive-gpu/summary.md), [entropic](../p5-e-optimal-entropic-gpu/summary.md) | CPU scaling and adaptive/entropic target 0.001. Fixed-budget CUDA uses solver tolerance 0.0 and 1,000 steps. The Q benchmark checks against 0.2, with recorded value/upper and paired CPU/CUDA differences. | Fixed-budget source reports 12/12 completed. Adaptive and entropic sources retain partial results with paired discrepancies. |
| [FP32/TF32 T4](../p5-fp32-approx-gpu/summary.md), [L4 run 7](../p5-fp32-approx-gpu/run7/summary.md) and [A100 run 16](../p5-fp32-approx-gpu/run16/summary.md) | Float64 final-target gap 1e-6. Reference is the same GPU's FP64 solver path. | Final-target checks passed on 17/17, 4/4 and 28/28 returned paths respectively. |

## Reused and new components

| Component | Provenance and decision |
|---|---|
| PyTorch | Reused tensor storage and `torch.linalg.cholesky`, `eigh`, `solve_triangular`; CUDA uses the backend libraries cuBLAS/cuSOLVER through PyTorch. |
| Ecosystem tools | The [architecture survey](../../docs/ARCHITECT_ECOSYSTEM_SURVEY.md) keeps PyDOE, SciPy, PyOptEx, OApackage and OpenTURNS for reference or CPU oracle work where scoped. Default runtime dependency remains PyTorch. ADR-07 defers custom CUDA/cuOED until a measured bottleneck and correctness gate. |
| Rank-one updates | TorchOED algorithms, §§149–152. See rank-one D/A/I implementation and timing Issues [#1112](https://github.com/JohnnyZPiggy/TorchOED/issues/1112) and [#1118](https://github.com/JohnnyZPiggy/TorchOED/issues/1118). |
| Away-step Frank–Wolfe and multiplicative updates | TorchOED algorithms, §§172/174. See [#1105](https://github.com/JohnnyZPiggy/TorchOED/issues/1105), [#1214](https://github.com/JohnnyZPiggy/TorchOED/issues/1214) and the [away/multiplicative evidence PR](https://github.com/JohnnyZPiggy/TorchOED/pull/1345). |
| Screening | TorchOED algorithms, §§189/190, [PR #1411](https://github.com/JohnnyZPiggy/TorchOED/pull/1411), [PR #1569](https://github.com/JohnnyZPiggy/TorchOED/pull/1569). |
| Burg mirror descent and support dropping | TorchOED algorithms, §§220/237, [PR #1564](https://github.com/JohnnyZPiggy/TorchOED/pull/1564), [PR #1675](https://github.com/JohnnyZPiggy/TorchOED/pull/1675). |
| PDHG and line search | TorchOED algorithms, §§240/241, [PR #1677](https://github.com/JohnnyZPiggy/TorchOED/pull/1677), [PR #1678](https://github.com/JohnnyZPiggy/TorchOED/pull/1678). |
| Adaptive and entropic E methods | TorchOED algorithms, §183, [PR #1331](https://github.com/JohnnyZPiggy/TorchOED/pull/1331), [PR #1346](https://github.com/JohnnyZPiggy/TorchOED/pull/1346). |
| Own Triton/CUDA kernels | None in this evidence. A cuOED comparison requires the separate promotion gate above. |

## Gaps

- [Final A/D screening and mirror](https://github.com/JohnnyZPiggy/TorchOED/blob/3b8d4b95b499e2a5b0581e658f51ed9907a51d47/reports/p5-screen-gpu-3/summary.md) records 22 measurements and four
  NOT_RUN rows after three assignment losses: D mirror CPU at 10⁶, A mirror CPU and CUDA at 10⁶,
  and A unscreened multiplicative CUDA at 10⁷ (seed 0). Completing those matched settings with
  stable custody would fill the remaining rows. The D CUDA mirror bound remains below target.
- At 10⁷ the collected D/A measurements are CUDA-only. Closing the same-host curve requires the
  CPU counterpart for each chosen CUDA case, with identical seed, method and stopping rule.
  The [L4 away report](../p5-away-1e7-gpu/summary.md) and
  [T4 run 3](../p5-approx-curves-gpu-run3/summary.md) retain the interrupted and time-budget rows.
- [A100 FP32/TF32 run 16](../p5-fp32-approx-gpu/run16/summary.md) has an interrupted A seed 4
  FP32 path and an A seed 4 TF32 path marked NOT_RUN. The source reports an incomplete comparison.
  Closing it requires both frozen paths and float64 reverification.
- [Adaptive E](../p5-e-optimal-adaptive-gpu/summary.md) and [entropic E](../p5-e-optimal-entropic-gpu/summary.md)
  have partial coverage. Complete the missing same-host rows at the original settings to extend those comparisons.
