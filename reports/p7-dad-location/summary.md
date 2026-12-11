# P7 Exit Benchmark — Deep Adaptive Design (DAD) Location Finding (#1576)

- **Verdict:** **NO MATCH** (`|ours - published| = 5.888 > 2 * sqrt(0.0468^2 + 0.036^2) = 0.118`)
- **Library pin (`source_sha`):** `c9e4262fcd45467b52d0cef66c55f5481fb61d6c` (merged `spce_policy_design` §199 (a) and `policy_eig_bounds` §196; zero `src/` changes)
- **Results SHA-256:** `1c4242c5e932d0946b8640aea88208bb0f61a4e6e071b2d73e747865bfd5e584` (`3273` bytes)
- **Hardware:** `NVIDIA L4` (`23034 MiB`, driver `580.82.07`), CPU `Intel(R) Xeon(R) CPU @ 2.20GHz` (12 threads)
- **Software:** Python `3.13.18`, PyTorch `2.14.1+cu130`, CUDA `13.0`
- **Compute units:** **3.49 CU** total for task (`188.43 -> 184.94`: `0.98 CU` on an initial T4 run reclaimed by Colab idle timeout + `2.51 CU` on the completed L4 run; task budget `<= 40 CU`; December cumulative `~115.2 / 200 CU` assuming ~111.7 CU after #1520, target `>= 150`, hard `185`), `science_seconds = 3279.51 s`, active assignments after stop: **0**
- **Seeds:** training `seed = 0` (model/CUDA seed `0`, generator seed `1`); evaluation `dad = 100`, `random = 200` (policy RNG `201`), `fixed_grid = 300`

## Paper Specification & Deviations

Reference: **Foster, Ivanova, Malik, Rainforth (ICML 2021, arXiv:2103.02438)**, Section 6.1 Table 1 (location finding, $T = 30$) and Appendix C.1 (`appendix_locfin.tex`, Experiment details — Location Finding, plus open-source reference `ae-foster/dad/location_finding.py`).

- **Model (exact match to Appendix C.1):** $K = 2$ sources in $d = 2$, $\theta_k \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0_2, I_2)$, $T = 30$, $\mu(\theta, \xi) = b + \sum_{k=1}^2 \alpha_k / (m + \|\theta_k - \xi\|^2)$ with $b = 0.1$, $m = 10^{-4}$, $\alpha_1 = \alpha_2 = 1$, and $\log y_t \mid \theta, \xi_t \sim \mathcal{N}(\log \mu(\theta, \xi_t), \sigma^2)$ with $\sigma = 0.5$. As in `ae-foster/dad`, the observation fed to the encoder is the noisy log-intensity $y_t \sim \mathcal{N}(\log \mu, \sigma^2)$.
- **Architecture (exact match to Section 4 / Eq. (10) & Appendix C.1):** Encoder `Linear(3, 256) -> ReLU -> Linear(256, 16)`, sum-pooled over history pairs $R(h_t) = \sum_{k=1}^t E(\xi_k, y_k)$ with $R(h_0) = 0 \in \mathbb{R}^{16}$, emitter `Linear(16, 2)`.
- **Training hyperparameters:** $L_{\text{train}} = 2000$, `steps = 50,000`, `lr = 5e-5`, `float32` training (final bounds evaluated in `float64` per §199 (d)).
  - **Recorded deviations forced by merged `spce_policy_design` / GPU time budget:**
    1. `n_train = 256` (paper used `2000`; `2000` timed at `302.7 ms/step` = `252 min` on L4, exceeding the 2 h cap; `256` ran at `61.9 ms/step` = `51.6 min`, `636.3 MB` peak VRAM).
    2. Merged `spce_policy_design` hardcodes `torch.optim.Adam(policy.parameters(), lr=lr)` with default `betas=(0.9, 0.999)` and constant learning rate; Appendix C.1 used `Adam(betas=(0.8, 0.998))` with exponential LR annealing `gamma = 0.98` every `1000` steps.
- **Evaluation (exact match to Appendix C.1):** `float64`, $L_{\text{eval}} = 5 \times 10^5$, $n_{\text{eval}} = 2048$ independent outer rollouts (64 chunks of 32 via `policy_eig_bounds`, combined algebraically to exact grand mean and exact `ddof=1` MC SE).
- **Baselines:** `random` draws $\xi_t \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0_2, I_2)$ (same as paper Table 1 Random); `fixed_grid` uses a deterministic $6 \times 5$ grid on $[-2, 2]^2$ (whereas paper Table 1 "Fixed" is a trained non-adaptive batch design).

## Training Curve Summary (`spce_policy_design`, $L_{\text{train}} = 2000$, $\log(L+1) = 7.601$)

Training wall time: **3094.72 s** (`61.89 ms/step`, peak GPU `636.3 MB`).

| Step | Train sPCE ($L=2000$) | Note |
|---:|---:|---|
| 1 | 3.278 | Initial policy |
| 5,000 | **7.382** | Rapid climb near $\log(2001) = 7.601$ |
| (peak) | **7.560** | Max over 50,000 steps |
| 12,500 | 7.326 | Beginning of post-peak drift |
| 25,000 | 6.625 | Steady degradation under constant LR |
| 37,500 | 5.805 | Continued degradation |
| 50,000 | 4.866 | Final iterate (`last_100_mean = 4.850`) |

## Final Float64 Bounds ($T = 30$, $L = 5 \times 10^5$, $n = 2048$) vs Published Table 1

Published error bars in Foster et al. (2021, Section 6.1 Table 1) are $\pm 1$ s.e. over 2048 rollouts.

| Method | Ours sPCE ($\pm$ SE) | Published sPCE ($\pm$ SE) | Ours sNMC ($\pm$ SE) | Published sNMC ($\pm$ SE) | Eval time (s) |
|---|---:|---:|---:|---:|---:|
| **Random** | `8.270 ± 0.042` | `8.303 ± 0.043` | `8.314 ± 0.044` | `8.322 ± 0.045` | 61.5 |
| **Fixed grid** ($6\times 5$ on $[-2,2]^2$) | `7.704 ± 0.047` | `8.838 ± 0.039` *(trained fixed)* | `7.745 ± 0.049` | `8.914 ± 0.038` *(trained fixed)* | 61.5 |
| **DAD** (final iterate, step 50k) | `5.038 ± 0.047` | **`10.926 ± 0.036`** | `5.045 ± 0.047` | **`12.382 ± 0.095`** | 61.8 |

- **Model/evaluator check:** Our `Random` baseline matches Table 1 within $1\sigma$ on both sPCE (`|8.270 - 8.303| = 0.033 <= 0.120`) and sNMC (`|8.314 - 8.322| = 0.008 <= 0.126`), confirming that the forward model, prior, likelihood, and `policy_eig_bounds` evaluator are faithful to Foster et al. (2021).
- **DAD verdict:** **NO MATCH** (`|5.038 - 10.926| = 5.888 > 2 * sqrt(0.0468^2 + 0.036^2) = 0.118`).

## Next Change to Try

Add optional `betas`, exponential LR decay (`lr_gamma`, `lr_decay_every`), and/or gradient clipping / best-iterate tracking to `spce_policy_design` in `src/torchoed/solvers/policy.py`: the training curve climbed cleanly to `7.560` (against the $\log(2001) = 7.601$ ceiling) by step 5,000–12,500 and then collapsed monotonically to `4.866` under constant-LR Adam (`betas=(0.9, 0.999)`), matching why Foster et al. (2021, Appendix C.1) required `betas=(0.8, 0.998)` with `gamma=0.98` every 1,000 steps.
