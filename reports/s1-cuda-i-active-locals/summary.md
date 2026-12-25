# S1-M2 CUDA maximin I with active-set local solves (#2327)

## Pre-registered predictions
- **P1:** CUDA head/base wall ≤ 0.5.
- **P2:** `reason == "certified"` and `ratio_bound_certified` head ≥ base − 1e-9.
- **P3:** CUDA head wall < Colab CPU head wall.

## Results (generated from `results.json`)

Commits measured (per Architect clarification, since `f2d098e` modified `src/torchoed/solvers/maximin.py` after `80afc352`):
- `base`: `e237066067b2a076215d162a718c3829047ff8ba`
- `head`: `80afc352d9c0b39f4be6144cdba58c622338da42`
- Frozen S1 check (all 3 runs): `Verified 5 frozen S1 inputs.` (`S1-M2` sha256 `ac8c18711be6607188b509b2845d95a3a196d9f685f8009b4a4210ee3d7166f6`)
- Problem: `maximin_design(F, "I", B=B, method="interior", screen=True)` on `S1-M2` with `B_k = I₂ + 0.5·e₁e₁ᵀ`; untimed `S1-M1` CUDA warm-up before each timed CUDA run.

| Run | Device | SHA | Wall (s) | CPU (s) | `_maximin_locals` (s) | Iterations | `reason` | `ratio_bound_certified` | `worst_efficiency_lower` |
|---|---|---|---|---|---|---|---|---|---|
| `base_cuda` | cuda | `e2370660` | 108.083 | 107.466 | 81.457 | 118 | `certified` | 0.999999727322 | 0.617169852657 |
| `head_cuda` | cuda | `80afc352` | 37.464 | 37.269 | 16.545 | 82 | `certified` | 0.999999905226 | 0.617169859496 |
| `head_cpu` | cpu (1t) | `80afc352` | 221.880 | 220.527 | 132.785 | 601 | `certified` | 0.999999485176 | 0.617169824812 |

### Derived ratios
- CUDA `head / base` wall: **0.3466×** (37.464 s / 108.083 s)
- CUDA `head / base` `_maximin_locals`: **0.2031×** (16.545 s / 81.457 s)
- `head_cuda / head_cpu` wall: **0.1688×** (37.464 s / 221.880 s)
- CUDA `ratio_bound_certified` (`head − base`): **+0.000000177904**

### Pre-registered scoring
- **P1:** PASS (`0.3466 <= 0.5`)
- **P2:** PASS (both `certified`, diff `+0.000000177904 >= -1e-9`)
- **P3:** PASS (`37.464 s < 221.880 s`)

## Environment & Colab budget
- **GPU / driver:** `Tesla T4, 580.82.07, 15360 MiB`
- **CUDA / torch / Python:** `13.0` / `2.14.1+cu130` / `3.13.18`
- **CPU:** `Intel(R) Xeon(R) CPU @ 2.00GHz` (2 vCPUs; CPU run used `torch.set_num_threads(1)`)
- **Colab session:** `s2327` (rate `1.32 CU/hr`), balance `300.00 -> 299.92` (**0.08 CU** used for task; December month ≈ **152.48 / 200 CU**, budget ≤ 3 CU)
- **Active assignments after stop:** `0` (`Usage rate: 0.00/hr`)
- **WSL artifact folder:** `~/sae-runs/2327/` (verified before `colab stop`)
  - `base_cuda.json`: `310ec153767f04a180d7641901fcd57d9a5f19995f084d6aa3a84caadf085678`
  - `head_cpu.json`: `1b32af467e7d32f7519be78e125b0039d47c9b8f45cdb955c95f0499240dbfd7`
  - `head_cuda.json`: `f8b8575ec47294c4416b39eb5366df584510900b1e639609cb24c8bd0be99b5a`
  - `results_raw.json`: `6989ffc343abb16231c6a8703cf279f940afcd7e8cb508f76be75adcc81790eb`

## Next change to try
Measure the already-merged seeded wider active-set local rounds (`f2d098e`, PR #2338) on the same Colab T4 against `head` (`80afc352`). With `_maximin_locals` now down from 81.457 s (75.4% of wall) to 16.545 s (44.2% of wall), the remaining **20.919 s** outside `_maximin_locals` (55.8% of wall) is the next dominant CUDA bottleneck to profile.

## LF SHA-256 of committed files
- `reports/s1-cuda-i-active-locals/run.py`: `3cfb0771d6bfbc6f6db123d6bf8fc9ae303b38c46c18e8e38805d9e422826a65`
- `reports/s1-cuda-i-active-locals/results.json`: `ed447337673887196cd74213cc749e3f293471a9a95169d096f02f3598acfefd`
