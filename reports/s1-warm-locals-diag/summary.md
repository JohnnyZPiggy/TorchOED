# S1-M2 Warm-Started `_maximin_locals` Diagnosis: Same-Host CUDA vs CPU (#2166)

- **Source SHA:** `86fb7f4c0b740e495c3cef90f0b4fd04d4575ccc` (`main`, containing `#2152` lazy scan and `#2159` warm start)
- **GPU / Driver:** Tesla T4 (15360 MiB), NVIDIA driver `580.82.07`
- **Python / PyTorch / CUDA:** `3.13.18` / `2.14.1+cu130` / CUDA `13.0` (CPU rows run on the same Colab VM with `torch.set_num_threads(1)`)
- **Compute units:** `0.29 CU` this task (`150.45 -> 150.16 CU` balance; December target ≥ 150 met, hard stop 185); **0 active assignments** confirmed after `colab stop`.
- **Frozen S1 input check:** `benchmarks/s1/cases.py --check` printed `Verified 5 frozen S1 inputs.` (`S1-M2` SHA-256 `ac8c18711be6607188b509b2845d95a3a196d9f685f8009b4a4210ee3d7166f6`).
- **Artifact integrity:** `results.json` (`108113 B`), SHA-256 `e21119ee3c0a53a3b484a276188ee2ab85117931625891a26fd56bc634363721`.

## Same-Host S1-M2 Table (`screen=True`, all 60 scenarios)

| Library | Device | Crit | Wall (s) | Locals (s) | Warm/Cold locals | Σ iters | Med iters | Med iter (ms) | Med supp | `ratio_bound` | Reason |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `warm` (`main`) | CUDA | D | 22.922 | 4.607 | **1.636×** | 246 | 4.0 | 10.505 | 2.0 | 0.999999715760 | `certified` |
| `cold` (`warm=False`) | CUDA | D | 13.607 | 2.816 | — | 0 | 0.0 | — | 2.0 | 0.999999711891 | `certified` |
| `warm` (`main`) | CUDA | A | 128.040 | 107.608 | **1.759×** | 6128 | 14.0 | 18.592 | 3.0 | 0.999999204853 | `certified` |
| `cold` (`warm=False`) | CUDA | A | 83.146 | 61.163 | — | 3338 | 21.0 | 18.424 | 6.0 | 0.999999529579 | `certified` |
| `warm` (`main`) | CPU (1 thr) | D | 27.151 | 13.943 | **1.009×** | 263 | 4.0 | 44.778 | 2.0 | 0.999999266262 | `certified` |
| `cold` (`warm=False`) | CPU (1 thr) | D | 31.245 | 13.815 | — | 0 | 0.0 | — | 2.0 | 0.999999722892 | `certified` |
| `warm` (`main`) | CPU (1 thr) | A | 52.322 | 27.347 | **0.575×** | 899 | 14.5 | 28.398 | 4.0 | 0.999999467579 | `certified` |
| `cold` (`warm=False`) | CPU (1 thr) | A | 81.925 | 47.522 | — | 1148 | 19.0 | 39.642 | 6.0 | 0.999999114793 | `certified` |

Note: CPU `A` finished all 60 scenarios well under 20 min (`52.3 s` warm, `81.9 s` cold), so full `maximin_design(..., screen=True)` was run on CPU too.

## Per-Scenario Finding

Warm-starting lowers median iterations on both devices (`21.0 -> 14.0` on CUDA A, `19.0 -> 14.5` on CPU A) with unchanged per-iteration time on CUDA (`18.42 -> 18.59 ms`), **but** on CUDA's `ai_updates` path three outlier scenarios (`j = 23, 24, 25`) blow up from `20–24` to `754–1,554` iterations (`+3,049` iterations / `+52.0 s`), driving total CUDA A iterations from `3,338` to `6,128` (`1.759×` locals wall), while on CPU's lazy-scan path there are no blowups (max delta `+7` iterations; `0.575×` locals wall).

Top CUDA A blowups (`cold -> warm`):
- `j = 23`: `21 (0.39 s, supp=5)` → `1554 (26.66 s, supp=2)` (`+1533` iters)
- `j = 25`: `20 (0.37 s, supp=6)` → `806 (13.69 s, supp=2)` (`+786` iters)
- `j = 24`: `24 (0.44 s, supp=6)` → `754 (12.85 s, supp=2)` (`+730` iters)

On **D**, cold hits `0` iterations on both devices (`sum_it = 0`), while warm forces `246` (CUDA) / `263` (CPU) extra iterations (`1.636×` CUDA locals, `1.009×` CPU locals).

## `#2167` Trigger Check

- Same-host CUDA A warm/cold locals ratio: **`1.759× > 1.05`** (MET)
- Same-host CPU A warm/cold locals ratio: **`0.575× ≤ 0.95`** (MET)
- Same-host CUDA D warm/cold locals ratio: **`1.636× > 0.95`** (gate both D and A to CPU only)

## Next Change to Try

Apply `#2167` immediately to restrict the `_maximin_locals` warm start to CPU (`F.device.type == "cpu"`), and separately investigate why the CUDA `ai_updates` path stalls on scenarios `j = 23, 24, 25` when warm-started (vs CPU's lazy-scan path, which completes the same scenarios without blowups).
