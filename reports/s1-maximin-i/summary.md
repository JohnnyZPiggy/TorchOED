# S1-M1 / S1-M2 Certified Maximin I Report (`screen=False` vs `True`, #2268)

- **Code SHA run:** `e839cb07441e606248cd77f6a7f1e52084e4d817` (PR #2272 head after its CHANGES fix)
- **Host / environment:** Colab `Intel(R) Xeon(R) CPU @ 2.00GHz` (runtime GPU: `Tesla T4`, no CUDA runs used), Python `3.13.18`, PyTorch `2.14.1+cu130`, `torch.set_num_threads(1)`.
- **Frozen check (`python benchmarks/s1/cases.py --check`):** `Verified 5 frozen S1 inputs.` (all 5 `[OK]`, recorded in `results.json`).
- **Inputs:** `S1-M1` (`m = 100 001`), `S1-M2` (`m = 1 000 001`), `K = 60`, `p = 2`, `B_k = I_2 + 0.5 * e_1 e_1^T` for all `k`.
- **Total time:** **774.674 s wall** / **758.500 s CPU** (within the 30-min cap).
- **Compute units:** `0.21 CU` (`349.26 -> 349.05`; December ≈ `152.1` of `200`). Runtime stopped (`0` active assignments).

## Results

| Case | `m` | `screen` | Wall (s) | CPU (s) | `reason` | `ratio_bound` | `ratio_bound_certified` | `worst_efficiency_lower` | `screened` | `iterations` |
|---|---|---|---|---|---|---|---|---|---|---|
| S1-M1 | 100,001 | `False` | 46.105 | 45.684 | `certified` | 0.9999995972834321 | 0.9999995971261931 | 0.6171698400473487 | — | 213 |
| S1-M1 | 100,001 | `True` | 47.184 | 46.752 | `certified` | 0.9999995972834321 | 0.9999995971261931 | 0.6171698400473487 | 0 | 213 |
| S1-M2 | 1,000,001 | `False` | 339.461 | 336.949 | `certified` | 0.9999998070299468 | 0.9999998068743485 | 0.617169853212301 | — | 558 |
| S1-M2 | 1,000,001 | `True` | 329.461 | 327.244 | `certified` | 0.9999998070299468 | 0.9999998068743485 | 0.617169853212301 | 0 | 558 |

**`screen=True / screen=False` wall ratio:**
- S1-M1: **1.0234×** (`47.184 / 46.105`)
- S1-M2: **0.9705×** (`329.461 / 339.461`)

The §323 I safe screen removed **0** candidates on both cases (`screened = 0`). Iterations and every bound are identical between the two settings, so `screen=True` did not change the solve. The 1.023× and 0.971× ratios are run-to-run timing variation; P3 is a HIT on timing noise, not a speed-up.

Note: `run.py` line 124 was edited after the run (without re-running) to read `sol["screened"]` instead of `sol.get("screened", 0)` so a missing key cannot read as `0`. The results above are from run SHA `e839cb07441e606248cd77f6a7f1e52084e4d817`.

## Pre-registered Predictions

- **P1:** **HIT** — S1-M2 I with `screen=True` returned `reason == "certified"` (`ratio_bound = 0.9999998070299468 >= 1 - 1e-6`).
- **P2:** **HIT** — S1-M2 `ratio_bound_certified = 0.9999998068743485 >= 1 - 1e-6` for both `screen=False` and `screen=True`.
- **P3:** **HIT** — S1-M2 `screen=True / screen=False` wall ratio is `0.9705 <= 1.0`.
- **P4:** **HIT** — `worst_efficiency_lower` agrees to `0.0` (exact match, `<= 1e-6`) between `screen=False` and `screen=True` on both S1-M1 (`0.6171698400473487`) and S1-M2 (`0.617169853212301`).

## Same-host D and A Comparison

not same-host (no prior S1-M2 D/A CPU `results.json` was run in this Colab session; prior reports ran on separate hosts/sessions).

## Next change to try

First, find out why the §323 (d) bound screens nothing on S1 I — for example, log at the final iterate the smallest margin (`threshold - upper envelope`) over candidates. After that, evaluate the §324 certified lazy maximin I scan (#2275) on S1-M1/S1-M2 and warm-start the active-set interior sub-solves (#2278).
