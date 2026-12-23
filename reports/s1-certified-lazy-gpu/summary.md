# S1-M2 Certified §311 Lazy Maximin Skip: Same-Host CUDA vs CPU (#2185)

- **Library SHA:** `f594efea771ef524f8997143c2c38d6305a8c348` (`main`, containing `#2175` `74ebb0c3` and `#2187` `31775e4f`)
- **GPU / Driver:** Tesla T4, NVIDIA driver `580.82.07`
- **Python / PyTorch / CUDA:** `3.13.18` / `2.14.1+cu130` / CUDA `13.0` (CPU rows run on the same Colab VM with `torch.set_num_threads(1)`)
- **Compute units:** `0.06 CU` this task (`350.16 -> 350.10 CU` balance; December target ≥ 150 met, hard stop 185); **0 active assignments** confirmed after `colab stop`.
- **Frozen S1 input check:** `benchmarks/s1/cases.py --check` printed `Verified 5 frozen S1 inputs.` (`S1-M2` SHA-256 `ac8c18711be6607188b509b2845d95a3a196d9f685f8009b4a4210ee3d7166f6`).
- **Artifact integrity:** `results.json` (`4420 B`), SHA-256 `2b2c0ca849d2db178f3453dc2d08e38d3379c26b1d2b2fe71cb0fae151389fe0` (LF).

## Same-Host S1-M2 Table (`method="interior"`, one untimed CUDA warm-up)

| Device | Crit | `screen` | Wall (s) | `screen=True / False` | `ratio_bound` | Reason | Mean `lazy_evaluated` |
|---|---|---|---:|---:|---:|---|---:|
| CUDA | D | `True` | 12.781 | **0.669×** | 0.999999712 | `certified` | 359,318.5 |
| CUDA | D | `False` | 19.114 | — | 0.999999712 | `certified` | — |
| CUDA | A | `True` | 82.685 | **0.927×** | 0.999999530 | `certified` | 367,937.0 |
| CUDA | A | `False` | 89.184 | — | 0.999999530 | `certified` | — |
| CPU (1 thr) | D | `True` | 28.870 | **0.754×** | 0.999999266 | `certified` | 430,353.0 |
| CPU (1 thr) | D | `False` | 38.274 | — | 0.999999266 | `certified` | — |
| CPU (1 thr) | A | `True` | 55.072 | **0.834×** | 0.999999468 | `certified` | 367,930.3 |
| CPU (1 thr) | A | `False` | 66.068 | — | 0.999999468 | `certified` | — |

## W26 G1 Ratio Check (`S1-M2 D`, `screen=True / screen=False ≤ 0.8×`)

- **CUDA (Tesla T4):** **`0.669×`** (`12.781 s / 19.114 s`) — **MET**
- **CPU (same VM, 1 thread):** **`0.754×`** (`28.870 s / 38.274 s`) — **MET**

## Next Change to Try

CUDA A (`82.685 s` with `screen=True`, `89.184 s` with `screen=False`) is still slower than 1-thread CPU A (`55.072 s` / `66.068 s`) even with the CPU-only warm start from `#2175`, because the unscreened local `ai_updates` solve dominates CUDA A runtime (~61 s in `#2174`). Next change to try: profile/port the lazy pairwise A scan (`§304`/`§307`) to CUDA or compare CUDA `ai_updates` vs pairwise/batched locals on S1-M2 A.
