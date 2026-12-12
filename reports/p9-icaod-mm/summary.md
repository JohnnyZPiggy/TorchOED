# ICAOD 1.0.2 Michaelis–Menten reproduction (#1630)

R 4.5.2, ICAOD 1.0.2. Probe run 48908037054, intermediate failed run 48909055760, main run 48909703906 at `be0cefcc8892b5868a3cb1d2e694111c107afd9c`. The main run used `function(V, K) list(x = ..., w = ...)` and completed both 300-iteration searches. No search was rerun for this report.

| K interval | ICAOD criterion | Independent continuum efficiency | Reference | Rescore |
|---|---:|---:|---:|---|
| [1, 10] | 0.977990429626 | 0.977990429626163 | 0.977990429626227 | MATCH |
| [0.1, 1] | 0.839225432420 | 0.839225432420251 | 0.839248108154533 | MATCH |

Rescore: `python reports/p9-icaod-mm/rescore.py <icaod_mm.json>` on torch 2.15.0+cpu in float64, using 100,000 geometric K points and endpoints. The returned X and weights are in results.json.

Direct local-efficiency check: **PASS**. ICAOD 1.0.2 returned 1 at K = 0.5 and 1 at K = 5 using its standardized criterion closure with a `cprior` constructed by `ICAOD::uniform`. See [run 49022946044](https://github.com/JohnnyZPiggy/TorchOED/actions/runs/49022946044). The original failed probe remains in the historical run artifacts.
