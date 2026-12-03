# W22 frozen ICAOD 1.0.2 discrete-prior logistic D/A/I reference

- **Issue:** #833 (W22 G2; frozen external reference before the new shared-prior solver; no TorchOED prior-optimal parity claimed).
- **Primary source:** ICAOD 1.0.2 manual robust example `res1.1` (fixed `x = (-3, 0, 3)`, 4 equally weighted `(a, b)` scenarios `{(0.5, 4), (1.5, 4), (0.5, 5), (1.5, 5)}`, `iter = 150`, `rseed = 1`).
- **Criteria scope:** D is the published fixed-x recipe (mean logdet); A uses the manual's user-criterion trace-inverse mechanism; I is a development extension with fixed uniform integration moments `B_j = M_j(w_unif)` (not a verbatim published I result). Continuous-domain ELB is not a finite-pool certificate.
- **R oracle run:** GitHub Actions `r-oracle.yml` run `47004498276` (single dispatch), R source SHA `4916df98f11c7b048bb0f5e6c03c00ff38e3edb8`, R version 4.5.2 (2025-10-31), ICAOD 1.0.2, R wall time `11.314s`.
- **Local rescore environment:** AMD Ryzen 7 4800H, Python 3.14.6, torch 2.15.0+cpu, `float64`, 1 CPU thread, `rseed = 1`, machine CPU load `12%`, `compare.py` wall time `0.019260s` (repeat `0.018220s`). Local timings are not compared across hosts.

| Criterion | Status | R weights (`x = -3, 0, 3`) | Weight check | Shared mean (R) | R cost | Abs / Rel diff | Uniform baseline | Verdict |
|---|---|---|---|---|---|---|---|---|
| D | PASS | `[1.89e-16, 0.500000, 0.500000]` | sum `1.0`, min `>= 0` (PASS) | `-9.79929956228509` | `9.799299562281` | `4.09e-12` / `4.17e-13` | `-10.603996812130026` | **PASS** |
| A | PASS | `[1.80e-15, 0.083670, 0.916330]` | sum `1.0`, min `>= 0` (PASS) | `9786.70895927888` | `9786.70895917258` | `1.06e-07` / `1.09e-11` | `24673.319103698683` | **PASS** |
| I | PASS | `[1.50e-17, 0.499221, 0.500779]` | sum `1.0`, min `>= 0` (PASS) | `1.3375168851116634` | `1.337516885112` | `3.37e-13` / `2.52e-13` | `2.000000000000015` | **PASS** |

## Scenario scores (TorchOED `weighted_information` + `d_optimality` / `-a_optimality` / `-i_optimality`)

- **D (R):** `[-8.670427881429234, -8.426383802094861, -11.127980880799353, -10.972405684816913]`
- **D (uniform):** `[-9.463175457616138, -9.237283145238386, -11.932194275835133, -11.783334369830445]`
- **A (R):** `[2730.421863292717, 670.189268452047, 32886.97081053961, 2859.253894831142]`
- **A (uniform):** `[7327.617084849345, 308.2890692291156, 89742.07405052391, 1315.2962101923642]`
- **I (R):** `[1.345550242799385, 1.3333571703532874, 1.3378225368347807, 1.3333375904592009]`
- **I (uniform):** `[2.0, 2.0, 2.0000000000000613, 2.0]`

## Verification and scope notes

- All 3 criteria agree with R's reported `cost` within `rtol = atol = 1e-10` (3/3 PASS); uniform weights are a non-optimal reference baseline only.
- Deterministic reproduction: running `.venv\Scripts\python.exe reports/w22-prior-logistic/compare.py` twice produced byte-identical `results.json` (SHA256 `385B59E13531E8C246CE236FF805AAD7D3083D92F4519D9274D402A3E6BF8125`).
- Combined R/Python lines: `31 + 68 = 99 <= 100`; 8 files in `reports/w22-prior-logistic/` plus 1 appended row in `reports/README.md`. No source/test/workflow/docs edits.
