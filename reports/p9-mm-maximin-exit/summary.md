# §231 Michaelis–Menten reproduction

{'cpu': 'AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD', 'python': '3.14.6', 'torch': '2.15.0+cpu', 'threads': 1}

Command: `python reports/p9-mm-maximin-exit/bench.py`.

box B&B budget-limited (tol 1e-4, max_boxes 16): not a certificate.
finite-scenario solve budget-limited (max_iter 2000): not converged unless reason = certified.
The exponential of the box lower bound uses grid-standardized units.

|K interval|Solver|Seconds|Continuum rescore|Minimizing K|Verdict|
|---|---|---:|---:|---:|---|
|[1.0, 10.0]|box|26.925|0.935577718702|1|NO MATCH|
|[1.0, 10.0]|finite|294.558|0.977838793382|1|MATCH|
|[0.1, 1.0]|box|147.494|0.802246209823|0.1|NO MATCH|
|[0.1, 1.0]|finite|260.932|0.838802451559|0.1|MATCH|
|[0.1, 10.0]|box|65.440|0.356965353535|0.1|NO MATCH|
|[0.1, 10.0]|finite|261.509|0.790045837418|0.1|NO MATCH|

See results.json for box bounds, termination, and interior-minimum flags.

Next change to try: assess the separately dispatched one-dimensional curvature certificates.
