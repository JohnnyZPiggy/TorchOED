# P7 Exit Benchmark (Run 2) — Deep Adaptive Design (DAD) Location Finding (#1591)

- **Verdict:** **NO MATCH** (`|10.488 - 10.926| = 0.438 > 2 * sqrt(0.0429^2 + 0.036^2) = 0.112`)
- **Library pin (`library_sha`):** `d8a3c021563e59d4e4be52df94dd63255a790712` (`spce_policy_design` §199 (a) + #1590 Adam betas and step LR decay, PR #1600; zero `src/` changes)
- **Frozen driver commit (`frozen_driver_sha`):** `7f55425968bc3c3a1492d08c89c4e23befdd6d46` (`reports/p7-dad-location-2/dad.py`, committed before execution and run once as-is)
- **Results SHA-256:** `6ea83baaa789e4cbb4ee6b49ab08ffe7b3523b71acff4fd076217a782493ab67` (`17321` bytes)
- **Hardware:** `Tesla T4` (`15360 MiB`, driver `580.82.07`; `L4`, `A100`, `G4` returned `503 Service Unavailable`), CPU `Intel(R) Xeon(R) CPU @ 2.00GHz` (2 threads)
- **Software:** Python `3.13.18`, PyTorch `2.14.1+cu130`, CUDA `13.0`
- **Compute units:** **6.90 CU** for task (`184.94 -> 178.04`, task budget `<= 25 CU`; December cumulative `~122.1 / 200 CU` from `~115.2 CU` after #1576, target `>= 150`, hard `185`), `science_seconds = 18787.81 s` (`18571.48 s` train + `216.33 s` eval), active assignments after stop: **0**
- **Seeds:** model/CUDA `seed = 0`; training stage generators `1, 2, 3`; evaluation `dad = 100`, `random = 200` (policy RNG `201`), `fixed_grid = 300`

## Paper Specification & Remaining Deviation

- Model, architecture (`Linear(3, 256) -> ReLU -> Linear(256, 16)`, sum pooling, `Linear(16, 2)`), float64 evaluation (`T = 30`, `L_eval = 5e5`, `n_eval = 2048`, `chunk = 32`), and baselines (`Random`, `6x5 Fixed grid`) are identical to PR #1586.
- Training uses Foster et al. (2021, Appendix C.1) hyperparameters via #1590: `n = 2000`, `L = 2000`, `50,000` total steps, `betas = (0.8, 0.998)`, `lr_gamma = 0.98`, `lr_decay_every = 1000`, base `lr = 5e-5`, `float32` training.
- **Only remaining deviation:** To stay under the 2 h Colab cell limit, training ran as three consecutive `spce_policy_design` calls on the same policy (`16,000`, `16,000`, `18,000` steps) with continuous stage base learning rates `5e-5 * 0.98^(offset/1000)` (`5.000e-5`, `3.619e-5`, `2.619e-5`) and `policy.state_dict()` checkpointed/reloaded between stages. Adam first/second moments restarted at each of the three calls. Only the final iterate (step 50,000) was evaluated.

## Training Curve (3 Stages, 50,000 Steps Total, `log(2001) = 7.6014` Ceiling)

| Stage / Step | `lr_start` | Training sPCE | Stage time (s) | ms/step | Peak GPU (MB) |
|---|---:|---:|---:|---:|---:|
| Stage 0 (steps 1–16,000) | `5.000e-5` | `3.289 -> 7.503` (max `7.538`) | 5946.5 | 371.7 | 4802.2 |
| Stage 1 (steps 16,001–32,000) | `3.619e-5` | `7.520 -> 7.524` (max `7.541`) | 5942.8 | 371.4 | 4802.3 |
| Stage 2 (steps 32,001–50,000) | `2.619e-5` | `7.527 -> 7.494` (max `7.538`) | 6682.2 | 371.2 | 4802.3 |

Checkpoints across concatenated history: step 1 `3.289`, step 5,000 `7.470`, step 12,500 `7.446`, step 25,000 `7.418`, step 37,500 `7.493`, step 50,000 `7.494` (`last_100_mean = 7.488`). Unlike PR #1586 (which peaked at `7.560` and collapsed to `4.866`), training stayed stable near the `log(2001) = 7.601` ceiling through step 50,000.

## Final Float64 Bounds ($T = 30$, $L = 5 \times 10^5$, $n = 2048$) vs Published Table 1

Published error bars in Foster et al. (2021, Section 6.1 Table 1) are $\pm 1$ s.e. over 2048 rollouts.

| Method | Ours sPCE ($\pm$ SE) | Published sPCE ($\pm$ SE) | Ours sNMC ($\pm$ SE) | Published sNMC ($\pm$ SE) | Eval time (s) |
|---|---:|---:|---:|---:|---:|
| **Random** | `8.291 ± 0.043` | `8.303 ± 0.043` | `8.349 ± 0.046` | `8.322 ± 0.045` | 72.7 |
| **Fixed grid** ($6\times 5$ on $[-2,2]^2$) | `7.722 ± 0.046` | `8.838 ± 0.039` *(trained fixed)* | `7.764 ± 0.049` | `8.914 ± 0.038` *(trained fixed)* | 72.5 |
| **DAD** (final iterate, step 50k) | `10.488 ± 0.043` | **`10.926 ± 0.036`** | `11.074 ± 0.066` | **`12.382 ± 0.095`** | 71.2 |

- **Evaluator check:** `Random` matches Table 1 within $1\sigma$ on both sPCE (`|8.291 - 8.303| = 0.012`) and sNMC (`|8.349 - 8.322| = 0.027`).
- **Progress vs PR #1586:** Adding paper optimizer settings (`n = 2000`, `betas = (0.8, 0.998)`, `lr_gamma = 0.98/1000`) eliminated the training collapse and raised final DAD sPCE from `5.038 ± 0.047` to `10.488 ± 0.043` (`+5.450` nats; `+2.197` nats over Random), leaving a `0.438`-nat gap to published `10.926 ± 0.036` (and `1.308` nats on sNMC: `11.074` vs `12.382`).
- **DAD verdict:** **NO MATCH** (`|10.488 - 10.926| = 0.438 > 0.112`).

## Next Change to Try

1. **Verify exact emitter architecture against `ae-foster/dad`:** Our `DADLocationPolicy` used a single linear emitter `Linear(16, 2)`, whereas Foster et al. (2021, Appendix C.1) uses a 2-layer MLP emitter (`Linear(16, 256) -> ReLU -> Linear(256, 2)`) and/or a 2-hidden-layer encoder, which increases policy expressivity once the training sPCE nears the `log(2001) = 7.601` ceiling.
2. **Eliminate Adam moment resets:** Run all 50,000 steps in a single `spce_policy_design` call on an L4/A100 (or pass/restore optimizer state across stages) so Adam moments do not reset at steps 16,000 and 32,000.
