# §235 exponential-decay maximin reproduction

{'cpu': 'AMD Ryzen 7 4800H with Radeon Graphics', 'torch': '2.15.0+cpu', 'python': '3.14.6', 'threads': 1}

Command: `python reports/p9-expdecay-maximin-exit/bench.py`.
finite-scenario solve budget-limited (max_iter 2000): not converged unless reason = certified.
Box B&B is budget-limited (tol 1e-4, max_boxes 16) and does not certify the continuum.

|b interval|Method|Seconds|Efficiency|Minimizing b|Interior|Verdict|
|---|---|---:|---:|---:|---|---|
|[1.0, 5.0]|finite|293.6985874000093|0.7850082813147763|1.0|False|NO MATCH|
|[1.0, 5.0]|box|258.85508780000964|0.6495004156792172|1.0|False|NO MATCH|
|[1.0, 20.0]|finite|262.99909430000116|0.6850215747356738|1.0|False|NO MATCH|
|[1.0, 20.0]|box|285.84808460000204|0.23483900727903861|1.0|False|NO MATCH|
|[0.5, 4.0]|finite|249.3168955999863|0.7761592431776709|4.0|False|NO MATCH|
|[0.5, 4.0]|box|268.3180261999951|0.7766632993946601|0.5|False|NO MATCH|

Next change to try: diagnose unfinished solves within a separate scoped experiment before changing the reference grid.
