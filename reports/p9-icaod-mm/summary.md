# ICAOD 1.0.2 Michaelis–Menten reproduction (#1630)

R 4.5.2, ICAOD 1.0.2. Probe run 48908037054, intermediate failed run 48909055760, main run 48909703906 at `be0cefcc8892b5868a3cb1d2e694111c107afd9c`. The main run used `function(V, K) list(x = ..., w = ...)` and completed both 300-iteration searches. No search was rerun for this report.

| K interval | ICAOD criterion | Independent continuum efficiency | Reference | Rescore |
|---|---:|---:|---:|---|
| [1, 10] | 0.977990429626 | 0.977990429626163 | 0.977990429626227 | MATCH |
| [0.1, 1] | 0.839225432420 | 0.839225432420251 | 0.839248108154533 | MATCH |

Rescore: `python reports/p9-icaod-mm/rescore.py <icaod_mm.json>` on torch 2.15.0+cpu in float64, using 100,000 geometric K points and endpoints. The returned X and weights are in results.json.

Required direct local-efficiency check: **BLOCKED**. The main artifact records `'prior' must be a list of class 'cprior'. See ?normal`. The earlier probe's scalar-argument/list candidate also returned `the condition has length > 1` on its fixed-parameter minimax path. Neither establishes efficiency 1 at K = 0.5 and K = 5 using ICAOD's own evaluation.

Next change to try: verify the actual ICAOD criterion closure at those two fixed parameters with the expected prior object and the observed callback format.
