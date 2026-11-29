# W20 frozen held-out H55-H56 (#664)

One R reference dispatch: [46208346630](https://github.com/JohnnyZPiggy/TorchOED/actions/runs/46208346630), source `93ce695b3dac066546776e0832bc03dc628c1166`; library/Studio `ec4788ee88291628a2434190783427e4e2f0183f`. R 4.5.2 (2025-10-31), all `tools/r_packages.txt` pins checked; verbatim `sessionInfo.txt` and downloaded artifact sizes/SHA-256 in `runtime.json`.

| Case | Frozen verdict (tolerance 1e-8) | Maximum relative difference | Worst quantity |
|---|---|---|---|
| H55 chickwts, Studio import / linear fit | NO MATCH | 3.121893799707458e-8 | feed ANOVA p |
| H56 OrchardSprays, Studio import / linear fit | NO MATCH | 3.2706106472454907e-6 | treatment ANOVA p |

H55 p: Studio `5.936420038799973e-10`, R `5.93641985347125e-10`. H56 treatment p: Studio `7.45489722408603e-12`, R `7.45492160623201e-12`. The frozen metric divides by the absolute reference value (floor 1e-300), including these small p-values. Coefficients, SEs and F values agree within 1.37e-14 relative across both cases. Both complete ANOVA tables and all scored values are in `results.json`; neither case is counted MATCH. ANOVA row counts agree (1 and 3), df 5 and 7/7/7.

Coefficient mapping is labels only, with identical column order and no refit: `Intercept` -> `(Intercept)`; H55 `feed[level]` -> `feedlevel` for horsebean, linseed, meatmeal, soybean, sunflower (baseline casein). H56 `rowpos[j]` -> `factor(rowpos)j` and `colpos[j]` -> `factor(colpos)j` for j=2..8 (baselines 1), then `treatment[L]` -> `treatmentL` for L=B..H (baseline A). H56 numeric position labels are imported as categorical strings, with all eight levels in their natural order. ANOVA term mapping: H55 feed -> feed; H56 rowpos, colpos, treatment -> factor(rowpos), factor(colpos), treatment, in that order.

Required input assertions PASS: 71/64 rows; 6 feed levels; 8 levels each of rowpos, colpos and treatment. Python 3.14.6, torch 2.15.0+cpu, CPU float64, one thread; unchanged w118 environment (optional NumPy initialization warning). First Studio capture 0.01253150001866743 s (complete capture-and-score script 0.015914300020085648 s). Each frozen R and Studio fit ran once; the observations saved in `runtime.json` are immutable inputs to subsequent scoring.

Required reproduction: `PYTHONPATH=src:studio python reports/w20-heldout/run.py` (PowerShell: `$env:PYTHONPATH='src;studio'; & '..\.sae-w118-final-venv\Scripts\python.exe' reports/w20-heldout/run.py`). Byte equality and final-head timing are recorded in the PR handoff. Result: 0 MATCH, 2 NO MATCH, 0 NOT_RUN; no changed calls, settings, tuning or extra cases. No core/Studio/docs/matrix changes, new tests, GPU or B0 run. Scratch `scratch/r-oracle/` retained until merge.
