# P5 / P11 GPU Benchmark: A-Optimal Approximate Design at `10⁶` on CUDA and Float32 A Search (#1945)

- **Library SHA:** `6b06838298cc060d4c8d260144b2748860dbdf64` (`main` at CLAIM time)
- **Artifacts SHA-256 (`results.json`, verified before `colab stop`):** `ecb84ebad5201b798b5c132ae001763ea4e93d8699f61b777c0c3ee33d851d6a`
- **Hardware & versions:** Tesla T4 (`15360 MiB`, driver `580.82.07`; L4 unavailable at allocation), Python `3.13.18`, PyTorch `2.14.1+cu130`, CUDA `13.0`, CPU `x86_64` (2 vCPUs, 1 PyTorch thread for CPU rows).
- **Compute units:** Start `156.86` CU -> post-stop `155.62` CU (`1.24` CU task; December ≈ `145.69` CU, well below `185` CU hard stop); `Active assignments: 0`, `Usage rate: 0.00/hr` confirmed after `colab stop`.
- **Protocol:** `seed=0`, standard-normal float64 `F` (`p=10`), `approximate_design(F, "A", method=M)` with defaults, `torch.cuda.synchronize()` around every timed region, `max_memory_allocated` per row, one subprocess per row, no profiler traces.

## Row 1 — `approximate_design(F, "A", method=M)` at `m = 10⁶` on CUDA (600 s cap) and Same-Host `m = 10⁵` Pairs (300 s CPU cap)

| Row | Device | Method | `m` | Status | Time (s) | Iterations | Float64 A-Eff Cert | Peak CUDA bytes | Peak RSS bytes | Same-Host CPU/CUDA |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| `cuda:A:away:1e6` | CUDA | `away` | `1 000 000` | PASS | `81.59` | `6 704` | `0.999999999035` | `5.29e8` | `1.06e9` | — |
| `cuda:A:multiplicative:f64:1e6` | CUDA | `multiplicative` | `1 000 000` | NOT_RUN | `> 600` | — | — | — | — | — |
| `cuda:A:mirror:1e6` | CUDA | `mirror` | `1 000 000` | NOT_RUN | `> 600` | — | — | — | — | — |
| `cuda:A:pdhg:1e6` | CUDA | `pdhg` | `1 000 000` | NOT_RUN | `> 600` | — | — | — | — | — |
| `cuda:A:away:1e5` | CUDA | `away` | `100 000` | PASS | `33.63` | `13 537` | `0.999999999024` | `6.05e7` | `1.06e9` | `4.72×` |
| `cpu:A:away:1e5` | CPU | `away` | `100 000` | PASS | `158.61` | `13 537` | `0.999999999024` | `0` | `6.33e8` | — |
| `cuda:A:multiplicative:f64:1e5` | CUDA | `multiplicative` | `100 000` | PASS | `217.07` | `36 676` | `0.999999999000` | `4.37e7` | `9.71e8` | `> 1.38×` |
| `cpu:A:multiplicative:1e5` | CPU | `multiplicative` | `100 000` | NOT_RUN | `> 300` | — | — | — | — | — |

## Row 2 — `gram="float32"` vs `gram="float64"` for A Multiplicative on CUDA (600 s cap)

| `m` | `gram="float32"` (s / status) | `gram="float64"` (s / status) | `f64 / f32` | Iterations (f32 / f64) | Float64 A-Eff Cert (f32 / f64) | Peak CUDA bytes (f32 / f64) |
|---:|---|---|---:|---|---|---|
| `100 000` | `216.92` (PASS) | `217.07` (PASS) | `1.001×` | `36 676 / 36 676` | `0.999999999000 / 0.999999999000` | `4.50e7 / 4.37e7` |
| `1 000 000` | `> 600` (NOT_RUN) | `> 600` (NOT_RUN) | — | — | — | — |

## Row 3 — `#1944` Cast-Once Comparison

- **Status:** `NOT_RUN` (`#1944` had no `ENGINEER_HANDOFF` at CLAIM time).

## Key Findings & Next Change to Try

1. At `m = 10⁶` under default `tol = 1e-9`, `away` is the only A-optimal method that completes within 600 s on Tesla T4, certifying float64 A-efficiency `0.999999999035` in `81.59 s` (`6 704` iterations, `504.0 MiB` / `528.5 MB` peak VRAM). At `m = 10⁵`, `away` is `4.72×` faster on CUDA than same-host CPU with identical iterations.
2. `multiplicative`, `mirror`, and `pdhg` all exceed the 600 s cap at `m = 10⁶` on T4; `gram="float32"` matches `gram="float64"` (`1.001×`, identical `36 676` iterations) at `m = 10⁵` rather than speeding up.
3. Note on `results.json`: `"converged": false` is an artefact (`approximate_design` returns no `converged` key, so `res.get("converged", False)` defaults to `False`); every PASS row reached `tol = 1e-9` (certificate ≥ `1 - 1e-9`, iterations < `max_iter`).
4. Note on `#1942` comparison: these rows use the default `tol = 1e-9`, whereas `#1942` used `tol = 1e-6` — this explains `away` `25.9 s → 81.6 s` and `multiplicative` `114 s → > 600 s` at `10⁶`; it is not a regression.
5. **Next change to try:** hoist the float32 cast of `F` once outside the iteration loop and replace 4096-row chunking on CUDA with a single GPU GEMM (tracked in `#1944`), and test restricted-Newton polish or warm-started `away` for `multiplicative` / `mirror` / `pdhg` at `m = 10⁶`.
