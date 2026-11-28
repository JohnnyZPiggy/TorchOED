# W19 frozen held-out H52-H54 (#649)

One reference dispatch: [46161805372](https://github.com/JohnnyZPiggy/TorchOED/actions/runs/46161805372), source `24b696d7ff0ae6ce48e505b241fc49e4b431db87`; library `66633d17c72aef6af2ba7e48ff9b9dafef35444b`. R version 4.5.2 (2025-10-31); all `tools/r_packages.txt` pins recorded and checked. Verbatim `sessionInfo()` and downloaded artifact sizes/SHA-256 are in `runtime.json` (Architect consolidation ruling, 10 files).

| Case | Frozen result | Worst relative difference / quantity |
|---|---|---|
| H52 ToothGrowth, Studio import / fit | NO MATCH | ANOVA F/p partition: Studio 5 rows (df 1,1,1,1,1), R 3 (df 1,2,2); full-metric maximum undefined, recorded as null |
| H53 PlantGrowth, Studio import / fit / profile | MATCH at 1e-8 | 1.5487945155618895e-15, ctrl.se |
| H54 cars, fixed-index residual bootstrap | MATCH at 1e-10 | 8.754109446708553e-15, upper interval ends |

H52 is a returned-output mismatch, not an API exception: the frozen interaction model fits, but the default Studio fit tests each dummy coefficient separately. No rows were regrouped, p-values recomputed, or settings changed. Coefficients max relative 3.9184342045594394e-15; SEs 9.57079083535996e-16. Both full ANOVA outputs remain in `results.json`; this case is not counted MATCH.

H52 coefficient order is identical after labels only: `Intercept` -> `(Intercept)`, `supp[VC]` -> `suppVC`, `dose[1.0]` / `dose[2.0]` -> `factor(dose)1` / `factor(dose)2`, and `supp[VC]:dose[...]` -> `suppVC:factor(dose)...`. Baselines OJ and dose 0.5. H53 order: `Intercept`, `group[trt1]`, `group[trt2]` -> `(Intercept)`, `grouptrt1`, `grouptrt2`; baseline ctrl. No refit or reordering.

H53 records all 18 quantities (fit, SE, CI ends and prediction-interval ends for ctrl/trt1/trt2). H54 interval lower = [-29.37773679630766, 3.0925775560670035], upper = [-3.44958747130568, 4.696870497798541]; R's original 50 x 999 indices in 1..50 are committed and passed as indices-1 with all other defaults.

Python 3.14.6, torch 2.15.0+cpu, Windows CPU float64, one thread; unchanged w118 environment (optional NumPy initialization warning). First TorchOED observation: 0.2090674 s. R and TorchOED calls ran once; their saved observations are immutable inputs to subsequent scoring. Required command: `PYTHONPATH=src:studio python reports/w19-heldout/run.py` (PowerShell: `$env:PYTHONPATH='src;studio'; & '..\.sae-w118-final-venv\Scripts\python.exe' reports/w19-heldout/run.py`). Reproduction timing and byte equality are recorded in the final-head PR handoff.

Required input assertions PASS: 60/30/50 data rows, indices 50 x 999 in 1..50. Results are reported as-is: 2 MATCH, 1 NO MATCH, 0 NOT_RUN. No new tests, tuning, extra cases, GPU, core/Studio changes, matrix edits or benchmark reruns. Scratch: task checkout `scratch/r-oracle/`, retained until merge.
