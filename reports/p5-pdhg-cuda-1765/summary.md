# P5 PDHG CUDA Batched-Bound Confirmation at m = 10^6 (#1765)

Recorded per the 2026-12-15 03:10 CET Architect ruling (option (a) accepted: CUDA D PASS confirmed, CUDA A recorded as `NOT_RUN`).

## Environment & Provenance

- **GPU:** NVIDIA Tesla T4 (`15360 MiB`, driver `580.82.07`)
- **Software:** PyTorch `2.14.1+cu130`, CUDA `13.0`
- **Library SHA:** `bfd5bf64597e6cecfd411ce8f832424106caced8` (PR #1758 batched-bound fix)
- **Driver SHA:** `d8b0b0b188e5b1408bba0b2b25457b65d42b22fa`
- **Problem:** `m = 1,000,000`, `p = 10`, `float64`, `seed = 1703`, `generator_device = "cuda"` (candidate matrix `F` generated directly on CUDA with no CPU copy)
- **Raw artifact:** `results.json` (727 bytes, SHA-256 `ba78dbba3972589a2012b39f40da6e640cece59db5bef189d76bcdbf05392524`, byte-identical to `~/sae-runs/1765/p51765-cuda-t4/results_final.json`)
- **Colab compute units:** `3.45 CU` (`173.08 -> 169.63`; December total ≈ `131.45 / 200 CU`; 0 active assignments confirmed after `colab stop`)

## Results

| Objective | Device | Status | `value` | `efficiency_bound` | `iterations` | `wall_s` | `weight_sum` | `cuda_max_mem_bytes` | `vm_rss_kb` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **D** | `cuda` | **PASS** (`<= 1` and `>= 1 - 1e-6`) | `13.609013730776404` | `0.9999994894315051` | `90` | `2007.52` | `1.0000000000000009` | `376,533,504` | `1,310,572` |
| **A** | `cuda` | **NOT_RUN** (stopped at `t = 9511.0 s`) | — | — | — | `>7500` | — | `384,535,552` | `1,333,848` |

## Notes & A `NOT_RUN` Reason

- **D confirmation:** CUDA PDHG D-optimal at `m = 10^6` reached `efficiency_bound = 0.9999994894315051` (within `[1 - 1e-6, 1]`) in `90` iterations (`2007.52 s`), confirming the #1758 batched-bound fix on CUDA. Generating `F` directly on CUDA kept host RSS flat (`1.31 GB` during D, `1.33 GB` during A).
- **A `NOT_RUN` reason:** Tesla T4 FP64 throughput is 1/32 of FP32; A ran > 7500 s (total session elapsed `9511.0 s`) without completing and was terminated. Per the Architect ruling, no A100 re-run is scheduled now.

## Next Change to Try

- Run the A-optimal `m = 10^6` CUDA confirmation on an A100 (full-rate FP64) with an explicit server-side hard stop (`signal.alarm` or an in-loop wall-clock check) at the declared cell budget.
