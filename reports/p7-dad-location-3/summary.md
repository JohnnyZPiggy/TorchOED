# P7 Exit — DAD Location Finding Run 3 (Adam State Kept Across Stages)

**Issue:** #1625 · **Verdict:** **MATCH** (`|10.839 − 10.926| = 0.0870 ≤ 0.1084 = 2·√(0.0405² + 0.036²)`)

## 1. Comparison vs Published Benchmark (Foster et al., ICML 2021, Table 1)

Evaluation: final-iterate `float64`, `T = 30`, `L_eval = 500,000`, `n_eval = 2048` rollouts (`chunk = 32`, `± 1 s.e.`).

| Policy | Run 3 sPCE | Run 2 sPCE | Published sPCE | Run 3 sNMC | Run 2 sNMC | Published sNMC | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| **DAD** | **10.839 ± 0.040** | 10.488 ± 0.043 | 10.926 ± 0.036 | **11.586 ± 0.068** | 11.074 | 12.382 ± 0.095 | **MATCH** (`|Δ| = 0.0870 ≤ 0.1084`) |
| **Random** | 8.270 ± 0.042 | 8.291 | 8.303 ± 0.043 | 8.314 ± 0.044 | — | 8.322 ± 0.045 | MATCH |
| **Fixed grid (6×5)** | 7.704 ± 0.047 | — | 8.838 ± 0.039 (trained) | 7.745 ± 0.049 | — | 8.914 ± 0.038 (trained) | Reference |

Keeping Adam first/second moments and continuous LR across the two stage boundaries (`16k / 16k / 18k = 50,000` steps) closed the `0.438`-nat gap from Run 2 (`10.488 -> 10.839`, `+0.351` nats sPCE and `+0.512` nats sNMC) and met the 2-sigma MATCH criterion on the published DAD location-finding benchmark.

## 2. Training Summary

- **Frozen driver & library SHA:** `6c149c3ab9771a341641aea7718e1d8953a24330` (`reports/p7-dad-location-3/driver.py`, unchanged throughout)
- **Architecture:** `DADLocationPolicy` (`Linear(3, 256) → ReLU → Linear(256, 16)`, sum pooling, `Linear(16, 2)`); pinned against `ae-foster/dad` in [ARCH.md](ARCH.md).
- **Optimizer:** `Adam(lr=5e-5, betas=(0.8, 0.998))`, `lr_gamma=0.98` every `1,000` steps, `float32` training (`n_train=2000`, `L_train=2000`, `T=30`), policy + Adam moments restored across stage boundaries.
- **Seeds:** base `0`, stage training seeds `[1, 2, 3]`, eval seeds `dad=100`, `random=200`, `fixed_grid=300`.
- **Total training time:** `14,061.58 s` (`281.23 ms/step`, peak GPU `4,802.24 MiB`), eval `62.34 s` (DAD) + `62.05 s` (Random) + `62.02 s` (Fixed grid).

| Stage | Steps | Offset | `lr_start` | Seed | Seconds | ms/step | Peak GPU (MiB) | `first` | `last` | `max` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 (Stage 1) | 16,000 | 0 | `5.000e-5` | 1 | 4,749.69 | 296.86 | 4,802.24 | 3.2889 | 7.4708 | 7.5324 |
| 1 (Stage 2) | 16,000 | 16,000 | `3.619e-5` | 2 | 4,380.53 | 273.78 | 4,802.09 | 7.4892 | 7.5012 | 7.5354 |
| 2 (Stage 3) | 18,000 | 32,000 | `2.619e-5` | 3 | 4,931.36 | 273.96 | 4,802.09 | 7.5207 | 7.5132 | 7.5384 |

## 3. Hardware, Software, Custody & Colab Accounting

- **Isolated controller preflight (2026-12-14 12:10 CET ruling):** **PASS** (0 Colab allocations, `~/sae-runs/1625/controller-preflight-v5/preflight.json`) — verified local subprocess `WORKER_EXITED` (`exit_code=0`), `PID_DOWNLOAD_FAILED` after 3 retries spaced `10.0 s` (`30.03 s`), and `PID_READ_RECOVERED` on retry 1.
- **GPU & versions:** `NVIDIA L4` (`23,034 MiB`, driver `580.82.07`), Python `3.13.18`, PyTorch `2.14.1+cu130`, CUDA `13.0`. (Stage 1 steps `0–4,000` were trained in prior custody on `Tesla T4` with the same frozen driver SHA `6c149c3a` and resumed bit-for-bit from verified `stage1-step4000.pt` SHA-256 `c7111e9032cedfab06141c9fd172a6959dc752cae4e2baf355b3d22574610dde`.)
- **Artifact SHA-256 custody (verified & committed before `colab stop`):**
  - `stage1.pt` (`69,912` B): `ae0e92366d0f6de54f0b2ba7321358f5867721f1995d7ce6a5cc7c51b6ea5911` (`stage1.sha256`)
  - `stage2.pt` (`69,976` B): `7c9aa076bd26d74c0fb5547f840ba351df74b2dc0dbba87f377568d5271370bc` (`stage2.sha256`)
  - `stage3.pt` (`69,976` B): `a423c5682aba14cec8df92b97499c3d87d60e1da1394d3788308fe23a69d9e0e` (`stage3.sha256`)
  - `results.json` (`60,895` B): `d44c96e7a5daedbb3e715c3cca6b1f0442afa885cb78e054bf1e38a29995088c`
- **Colab CU usage:** `169.63 -> 158.57 = 11.06 CU` this run (`p71625-v5-l4` steps 4k–12k: `2.90 CU`, `p71625-v5b-l4` steps 12k–50k + eval: `8.16 CU`). Task total: `1.66 + 11.06 = 12.72 CU` (≤ `25.00 CU` cap). December total: `≈ 142.51 / 200 CU` (≤ `185 CU` hard stop).
- **Cleanup confirmed:** `colab stop -s p71625-v5b-l4` succeeded; `colab sessions` shows no active sessions; `colab usage` confirms **`Active assignments: 0`**, `Usage rate: 0.00/hr`, balance `158.57 CU`.

## 4. Next Change to Try

P7 exit MATCH is achieved (`10.839 ± 0.040` vs `10.926 ± 0.036`). If future work investigates the remaining `sNMC` gap (`11.586` vs `12.382`), test multi-seed variance across 3–5 independent seeds or single-pass 50k training without stage-seed resets.
