# Section 231 Michaelis–Menten reproduction — BLOCKED

Command: `python reports/p9-mm-maximin-exit/bench.py` under a 1750 s watchdog. Python 3.14.6, torch 2.15.0+cpu, AMD Ryzen 7 4800H, one torch thread.

The first [1,10] box run took 27.54 s and stopped at 16 boxes. Continuum efficiency 0.935577718702 at K=1 versus reference 0.977990429626 (NO MATCH). Grid-standardized exp(lower) = 0, consistent with that value. Box B&B budget-limited (tol 1e-4, max_boxes 16): not a certificate.

The first finite-scenario row was interrupted at the 1750 s whole-run watchdog. All subsequent rows are NOT_RUN. The two focused tests passed in 19.94 s total (0.04 s oracle, 13.36 s box solver).

Next change to try: measure finite-scenario solver cost separately before changing the frozen grid or tolerance.
