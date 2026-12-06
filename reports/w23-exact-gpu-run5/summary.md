# W23 exact GPU run5 (#1145): 14/24 PASS, 6/24 BLOCKED, 1/24 RUNNING, 3/24 NOT_RUN (Tesla T4, partial)
Library `70994ad4bb3ff233e997b0ae5c264c44c4708f2d`; adapter `f8bf943ec51f09590097f6ef7338a1cf23b37174`; session terminated by Colab between `03:27:38Z` and `03:53:04Z` (~2 h after allocation) during `U/100000/A/cpu`.
Driver `bench.py` (64 lines, blob `e5aa807f94b6fba86af3c3532c4614c9723ae8ec`): exact 2-line diff from run4 blob `eb7d6b4694e6c592a8b8e6a1272488f2d7247cf1` (lines 4 and 15); frozen cells/seeds/scoring/tolerances.
Hardware: Tesla T4 (`15360 MiB`, cc `7.5`, driver `580.82.07`); Python `3.13.16`, torch `2.14.1+cu130`, CUDA `13.0`; Colab CLI `0.7.4`; Intel Xeon `2.00 GHz`, `2` threads.
Unstructured exact A/I CUDA completed: **4/4 PASS** (`U/1000` and `U/10000` A/I, zero CUDA exceptions). Paired CPU vs CUDA: **4/4 completed pairs PASS** (`ids_equal=true`, `objective_difference=0.0` at rtol `1e-10`).
Shared CPU rescoring: **14/14 PASS**, max abs diff `3.55e-15`. W12 CPU reproduction (B4/S4 D/A/I): **6/6 PASS**, max abs diff `3.55e-15`. No pooling with run4 (#991) or #879.
| case/m | crit | CPU s (status) | CUDA s (status) | peak GPU (B) | CPU/CUDA | ids_eq | obj_diff |
|---|---|---|---|---|---|---|---|
| B4/81 | D | 1.881 (PASS) | BLOCKED | — | NOT_RUN | — | — |
| B4/81 | A | 4.156 (PASS) | BLOCKED | — | NOT_RUN | — | — |
| B4/81 | I | 3.255 (PASS) | BLOCKED | — | NOT_RUN | — | — |
| S4/81 | D | 3.691 (PASS) | BLOCKED | — | NOT_RUN | — | — |
| S4/81 | A | 3.263 (PASS) | BLOCKED | — | NOT_RUN | — | — |
| S4/81 | I | 5.010 (PASS) | BLOCKED | — | NOT_RUN | — | — |
| U/1000 | A | 8.040 (PASS) | 3.319 (PASS) | 535,501,312 | 2.42x | true | 0.0 |
| U/1000 | I | 27.762 (PASS) | 1.450 (PASS) | 580,963,328 | 19.14x | true | 0.0 |
| U/10000 | A | 843.762 (PASS) | 25.646 (PASS) | 421,500,416 | 32.90x | true | 0.0 |
| U/10000 | I | 503.554 (PASS) | 15.890 (PASS) | 418,713,088 | 31.69x | true | 0.0 |
| U/100000 | A | RUNNING (session ended) | NOT_RUN | — | NOT_RUN | — | — |
| U/100000 | I | NOT_RUN | NOT_RUN | — | NOT_RUN | — | — |
Structured B4/S4 CUDA 6/6 BLOCKED verbatim: existing CPU-only guards (`ValueError: blocked search requires CPU float64 features` / `split-plot search requires CPU float64 features`).
`U/100000/A/cpu` (2-thread Xeon) was still running when Colab terminated `sae-exact1145-t4` (~2 h after allocation); `U/100000/A/cuda` and `U/100000/I` remain `NOT_RUN`.
Full per-path objectives, efficiency floors, design IDs, peak GPU bytes, and verbatim exceptions are recorded in `results.json`.
Prechecks: authenticated Colab CLI PASS (`266.52` CU, `0` sessions, `0` assignments, `0.00/hr`). Allocation one-pass: A100 unavailable, H100 rejected (quota), T4 allocated (`sae-exact1145-t4`).
Artifact custody: last active poll (`03:27:38Z`) remote `/content/g1-crossover-run5.json` and local `reports/w23-exact-gpu-run5/results.json` match (`23348` B, SHA-256 `693c7b55c2acd27d09003e4f9122103e8f73190b20d6107f05ece5d3cede9a4f`).
CU accounting: balance `266.52 -> 264.04` CU; task `2.48` displayed / `2.61` conservative CU (<= `50` CU cap); December `30.85` displayed / `34.13` conservative CU (of `200` budget, `185` hard stop).
Colab runtime released: yes (terminated by server; stale local entry pruned; fresh authenticated readback `0` sessions, `0` assignments, `0.00/hr`).
Next change to try: run `U/100000` A/I CUDA-first or on a higher-vCPU GPU host (A100 when available) so `U/100000/A/cpu` on a 2-thread T4 host does not hit Colab's ~2 h session limit before CUDA runs.
