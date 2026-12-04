# W23 exact GPU run4 (#991): 17/24 PASS, 7/24 BLOCKED (NVIDIA L4)
Library `70994ad4bb3ff233e997b0ae5c264c44c4708f2d`; adapter `ad6a99e942d74743b9bb3497013f20caaa6cee6d`; science `12645.56 s` (`3.51 h` <= `18000 s`).
Driver `bench.py` (64 lines, blob `eb7d6b4694e6c592a8b8e6a1272488f2d7247cf1`): exact 3-line diff from `4fac423f4d3aa7988a6783235a4198785549e4e7`; frozen cells/seeds/scoring/tolerances.
Hardware: NVIDIA L4 (`23034 MiB`, cc `8.9`, driver `580.82.07`); Python `3.13.16`, torch `2.14.1+cu130`, CUDA `13.0`; Colab CLI `0.7.4`; Intel Xeon `2.20 GHz`, `12` threads.
Unstructured exact A/I CUDA: **6/6 PASS** (zero CUDA exceptions after #975 + #989). Paired CPU vs CUDA: **5/5 completed pairs PASS** (`ids_equal=true`, `objective_difference=0.0` at rtol `1e-10`).
Shared CPU rescoring: **17/17 PASS**, max abs diff `3.55e-15`. W12 CPU reproduction (B4/S4 D/A/I): **6/6 PASS**, max abs diff `3.55e-15`. No pooling with #879, #986, or #990.
| case/m | crit | CPU s (status) | CUDA s (status) | peak GPU (B) | CPU/CUDA | ids_eq | obj_diff |
|---|---|---|---|---|---|---|---|
| B4/81 | D | 1.851 (PASS) | BLOCKED | — | NOT_RUN | — | — |
| B4/81 | A | 2.920 (PASS) | BLOCKED | — | NOT_RUN | — | — |
| B4/81 | I | 2.698 (PASS) | BLOCKED | — | NOT_RUN | — | — |
| S4/81 | D | 5.688 (PASS) | BLOCKED | — | NOT_RUN | — | — |
| S4/81 | A | 3.349 (PASS) | BLOCKED | — | NOT_RUN | — | — |
| S4/81 | I | 3.377 (PASS) | BLOCKED | — | NOT_RUN | — | — |
| U/1000 | A | 3.974 (PASS) | 2.633 (PASS) | 535,501,312 | 1.51x | true | 0.0 |
| U/1000 | I | 6.005 (PASS) | 1.043 (PASS) | 580,963,328 | 5.76x | true | 0.0 |
| U/10000 | A | 204.854 (PASS) | 17.735 (PASS) | 421,500,416 | 11.55x | true | 0.0 |
| U/10000 | I | 119.941 (PASS) | 9.816 (PASS) | 418,713,088 | 12.22x | true | 0.0 |
| U/100000 | A | 4223.966 (PASS) | 832.018 (PASS) | 419,072,000 | 5.08x | true | 0.0 |
| U/100000 | I | BLOCKED (7200s pair cap) | 2501.690 (PASS) | 419,705,344 | NOT_RUN | — | — |
Structured B4/S4 CUDA 6/6 BLOCKED verbatim: existing CPU-only guards (`ValueError: blocked search requires CPU float64 features` / `split-plot search requires CPU float64 features`).
`U/100000/I/cpu` hit the frozen 7200 s pair cap (`TimeoutError: first of7200s pair/18000s science budget reached` in `_linear_removal_tiles`, after `2501.69 s` CUDA + ~`4698 s` CPU).
Full per-path objectives, efficiency floors, design IDs, peak GPU bytes, and verbatim exceptions are recorded in `results.json`.
Prechecks: 3/3 DNS + authenticated Colab CLI checks PASS (`280.42` CU, `0` assignments). Allocation one-pass: H100 rejected (quota), A100 unavailable, L4 allocated (`sae-exact991-l4`).
Artifact custody: remote `/content/g1-crossover-run4.json` and local `reports/w23-exact-gpu-run4/results.json` match (`31600` B, SHA-256 `7676ef8b0f615fa97ca95f765a58d5fa790fdf31f475b334f17aa33cfe1742cd`); pushed in commit `cb5a223` before `colab stop`.
CU accounting: balance `280.42 -> 270.57` CU; task `9.85` displayed / `10.02` conservative CU (<= `40` CU cap); December `24.32` displayed / `25.96` conservative CU (of `200` budget, `185` hard stop).
Colab runtime released: yes (`colab stop --session sae-exact991-l4` PASS; fresh authenticated readback `0` sessions, `0` assignments, `0.00/hr`).
Next change to try: update capability matrix / CHANGELOG with L4 exact A/I CUDA speedups (1.51x–12.22x, exact parity), and scope CUDA support for blocked/split-plot designs or a higher CPU cap for `U/100000/I` if a paired `10^5` I ratio is needed.
