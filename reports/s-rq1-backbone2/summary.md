# Phase S RQ1 — Second Frozen Backbone (`all-MiniLM-L6-v2`) on BANKING77 + LEDGAR (#2305)

- **Code SHA run:** `a60628cefccb992171054d853fe981b096f27f9f` (with `PREDICTIONS.md` and pinned model revision committed first, alone).
- **Command:** `..\.sae-p14-w87\venv\Scripts\python.exe benchmarks/p14/rq1_backbone2.py`
- **Host / environment:** `AMD Ryzen 7 4800H with Radeon Graphics` (`Windows-11-10.0.26300-SP0`), `torch.set_num_threads(4)`, Python `3.14.6`, PyTorch `2.15.0+cpu`, transformers `5.27.1`, datasets `5.2.0`.
- **Total time (extraction + evaluation):** **325.1 s wall** / **1209.8 s summed CPU** (within the 30-min cap).
  - BANKING77: extraction `52.8 s` wall / `211.6 s` CPU; eval `68.6 s` wall / `258.1 s` CPU; pool `(9003, 384)`; selected `alpha = 0.001`.
  - LEDGAR: extraction `88.9 s` wall / `367.5 s` CPU; eval `97.4 s` wall / `362.0 s` CPU; pool `(15000, 384)`; selected `alpha = 0.01`.
- **Model & dataset licences:**
  - Backbone: `sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (`apache-2.0`), attention-mask mean pooling of `last_hidden_state`, float32, no L2 normalisation, `MAX_SEQ_LEN = 32`.
  - BANKING77: `PolyAI/banking77@1846984189f2bc0ac51c6fc3a600fa9e1714e0c6` (`cc-by-4.0`, 77 classes, index SHA-256 verified against `benchmarks/p14/cases.json`: `b5d2807a` / `dd9e833a` / `8dcd9fb2`).
  - LEDGAR: `coastalcph/lex_glue@c23fdff1a6bf74e0e1a71cb86f1e781d37da888c`, config `ledgar` (`cc-by-4.0`, 100 classes, index SHA-256 verified against `rq1_prospective_3.py`: `12bf185f` / `af867936` / `13bd0c31`).

## Pre-registered Predictions (`PREDICTIONS.md`)

- **P1:** **MISS (2/4)** — `logdet` held-out accuracy < random mean − 2 pp in 2 of 4 cells:
  - BANKING77 `k = 500`: `−8.39 pp` (HIT)
  - BANKING77 `k = 2000`: `−6.40 pp` (HIT)
  - LEDGAR `k = 500`: `−1.01 pp` (MISS)
  - LEDGAR `k = 2000`: `−1.68 pp` (MISS)
- **P2:** **MISS (0/4)** — `logdet` had `D3 < 1.2` and `D4 < 1.5` in all 4 cells (`D3 = 1.08–1.15`, `D4 = 1.22–1.32`).
- **P3 (warning rule: `D3 ≥ 1.2 or D4 ≥ 1.5` ⇒ drop > 2 pp):** **5/8 hits**.
  - `banking77 k=500 logdet`: warn=`False`, diff=`−8.39 pp` (drop=`True`) → MISS
  - `banking77 k=500 diversity`: warn=`True`, diff=`−2.29 pp` (drop=`True`) → HIT
  - `banking77 k=2000 logdet`: warn=`False`, diff=`−6.40 pp` (drop=`True`) → MISS
  - `banking77 k=2000 diversity`: warn=`False`, diff=`+0.19 pp` (drop=`False`) → HIT
  - `ledgar k=500 logdet`: warn=`False`, diff=`−1.01 pp` (drop=`False`) → HIT
  - `ledgar k=500 diversity`: warn=`True`, diff=`−11.28 pp` (drop=`True`) → HIT
  - `ledgar k=2000 logdet`: warn=`False`, diff=`−1.68 pp` (drop=`False`) → HIT
  - `ledgar k=2000 diversity`: warn=`True`, diff=`−1.61 pp` (drop=`False`) → MISS

## Per-Cell Results (`all-MiniLM-L6-v2`)

| Dataset | `alpha` | `k` | Selector | Held-out acc | Δ vs rand | D1 coverage | D2 TV | D3 norm ratio | D4 lev ratio |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| BANKING77 | 0.001 | 500 | random (5 seeds) | 0.7608 ± 0.0080 | — | 0.995 | 0.149 | 1.00 | 1.00 |
| BANKING77 | 0.001 | 500 | logdet | 0.6769 | −8.39 pp | 0.974 | 0.240 | 1.10 | 1.31 |
| BANKING77 | 0.001 | 500 | diversity | 0.7380 | −2.29 pp | 1.000 | 0.195 | 1.03 | 1.83 |
| BANKING77 | 0.001 | 2000 | random (5 seeds) | 0.8873 ± 0.0025 | — | 1.000 | 0.064 | 1.00 | 1.00 |
| BANKING77 | 0.001 | 2000 | logdet | 0.8234 | −6.40 pp | 1.000 | 0.202 | 1.08 | 1.22 |
| BANKING77 | 0.001 | 2000 | diversity | 0.8893 | +0.19 pp | 1.000 | 0.106 | 0.98 | 1.35 |
| LEDGAR | 0.01 | 500 | random (5 seeds) | 0.5475 ± 0.0069 | — | 0.916 | 0.163 | 1.00 | 0.99 |
| LEDGAR | 0.01 | 500 | logdet | 0.5373 | −1.01 pp | 0.910 | 0.216 | 1.15 | 1.32 |
| LEDGAR | 0.01 | 500 | diversity | 0.4347 | −11.28 pp | 0.950 | 0.278 | 1.17 | 2.19 |
| LEDGAR | 0.01 | 2000 | random (5 seeds) | 0.6536 ± 0.0037 | — | 0.992 | 0.072 | 1.00 | 1.00 |
| LEDGAR | 0.01 | 2000 | logdet | 0.6369 | −1.68 pp | 0.980 | 0.178 | 1.11 | 1.25 |
| LEDGAR | 0.01 | 2000 | diversity | 0.6376 | −1.61 pp | 0.990 | 0.216 | 1.10 | 1.72 |

## Side-by-Side Comparison with `SmolLM2-135M` (#2024 / #2294)

| Dataset | `k` | Selector | `SmolLM2-135M` Δ vs rand (D3 / D4) | `all-MiniLM-L6-v2` Δ vs rand (D3 / D4) |
|---|---:|---|---|---|
| BANKING77 | 500 | logdet | −33.19 pp (1.90 / 4.42) | −8.39 pp (1.10 / 1.31) |
| BANKING77 | 500 | diversity | −40.79 pp (1.85 / 4.74) | −2.29 pp (1.03 / 1.83) |
| BANKING77 | 2000 | logdet | −20.02 pp (1.56 / 2.75) | −6.40 pp (1.08 / 1.22) |
| BANKING77 | 2000 | diversity | −12.94 pp (1.50 / 2.71) | +0.19 pp (0.98 / 1.35) |
| LEDGAR | 500 | logdet | −9.94 pp (1.45 / 2.43) | −1.01 pp (1.15 / 1.32) |
| LEDGAR | 500 | diversity | −10.96 pp (1.54 / 3.49) | −11.28 pp (1.17 / 2.19) |
| LEDGAR | 2000 | logdet | −8.22 pp (1.32 / 1.95) | −1.68 pp (1.11 / 1.25) |
| LEDGAR | 2000 | diversity | −7.49 pp (1.24 / 2.06) | −1.61 pp (1.10 / 1.72) |

On `all-MiniLM-L6-v2`, `logdet` is associated with smaller accuracy drops and smaller `D3`/`D4` ratios than on `SmolLM2-135M` across all 4 cells. Meanwhile, `D2` TV shift remains elevated for `logdet` on BANKING77 (`0.240` / `0.202` vs random `0.149` / `0.064`) even when `D3`/`D4` fall below the `#2284` thresholds, which corresponds to the two false negatives in P3. All findings are observational and associated with selection behaviour on these two frozen backbones and two datasets.

## Report File LF SHA-256

- `reports/s-rq1-backbone2/PREDICTIONS.md`: `bdda96b6cbb713aa1e6c13a220030aebebb561c3f826cb7efc68608390fd9a96`
- `benchmarks/p14/rq1_backbone2.py`: `ae536a7f9021ccb94644fae59d2d847c38698df8a90e1a50ae0a13e42301be61`
- `reports/s-rq1-backbone2/results.json`: `3f4b7cef07d4378b72070b7bbfaba39df09838ed4c48ca2521999ae988a68418`
- `reports/s-rq1-backbone2/summary.md`: `<self>`
