# §233 theophylline reference reproduction

{'cpu': 'AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD', 'python': '3.14.6', 'torch': '2.15.0+cpu', 'threads': 1}

Command: `python reports/p8-theophylline/bench.py`.
Derivative bounds: float64 sup estimate, not certified.
The paper was not accessed. This compares against the verified §233 reference from the recalled nominal values.

|T|Grid|Seconds|Log det|Efficiency|Continuum bound|Max sensitivity|Verdict|
|---:|---:|---:|---:|---:|---:|---:|---|
|24|1001|0.6835|7.3864452338|0.9992512314|0.1275025283|3.00710699|MATCH|
|24|4001|79.9165|7.3886765731|0.9999947307|0.7013282370|3.00003723|NO MATCH|
|24|24001|123.9789|7.3886912306|0.9999996165|0.9883030605|3.00000351|NO MATCH|
|30|1001|37.0972|7.3862696134|0.9991927368|0.0852264285|3.00826510|MATCH|
|30|4001|18.1064|7.3884642383|0.9999239553|0.6003272219|3.00068262|MATCH|
|30|24001|44.7316|7.3886923577|0.9999999922|0.9818455550|3.00000002|MATCH|

For T = 24, the final cluster mean misses the section 233 time by 2.757856 grid spacings at n_grid = 4001 and 5.134879 grid spacings at n_grid = 24001. NO MATCH is from the cluster-time criterion; the D-efficiency vs §233 is ≥ 0.99999 on both rows.
