# OEDBench robust D-maximin catalogue over parameter boxes (#1918)

Environment: `{'source': 'f5eb23ea0200', 'cpu': 'AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD', 'python': '3.14.6', 'torch': '2.15.0+cpu', 'threads': 1}`
Command: `.venv\Scripts\python.exe benchmarks/oedbench/catalogue_robust.py` (`eps=0.005`, `tol=1e-6`, `max_boxes=16384`, `master="interior"`, `whiten=True`, metric bounds, 600 s/row)

| id | model | box | grid | [exp(L), exp(U)] | rescore | published | boxes | rounds | support | sec | reason |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| mm-1-10 | michaelis_menten | [1.0, 10.0] | 1/200 + pts (201) | [0.973175, 0.978039] | 0.977948 | 0.977990 | 2267 | 13 | 3 | 573.43 | certified |
| mm-0.1-1 | michaelis_menten | [0.1, 1.0] | 1/200 + pts (202) | [0.835549, 0.839638] | 0.838989 | 0.839248 | 92 | 12 | 5 | 26.22 | certified |
| mm-0.1-10 | michaelis_menten | [0.1, 10.0] | 1/100 + pts (102) | [0.790941, 0.794885] | 0.794182 | 0.794550 | 2841 | 15 | 4 | 500.92 | certified |
| exp-1-5 | exp_decay | [1.0, 5.0] | 1/1000 + pts (1002) | — | — | 0.787541 | — | — | — | 600.03 | timeout_600s |
| exp-1-20 | exp_decay | [1.0, 20.0] | 1/1000 + pts (1004) | — | — | 0.690912 | — | — | — | 600.04 | timeout_600s |
| exp-0.5-4 | exp_decay | [0.5, 4.0] | 1/1000 + pts (1002) | [0.775162, 0.778855] | 0.778582 | 0.778659 | 78 | 10 | 11 | 573.81 | certified |
| logistic-0_1-0_3 | logistic | [[0.0, 0.0], [1.0, 3.0]] | [-1, 1] step 0.02 (101) | [0.813692, 0.817754] | 0.816427 | — | 807 | 16 | 6 | 162.21 | certified |
| logistic-m0.5_0.5-2_3 | logistic | [[-0.5, 2.0], [0.5, 3.0]] | [-1, 1] step 0.02 (101) | [0.928756, 0.932805] | 0.931472 | — | 346 | 15 | 6 | 84.05 | certified |
| emax-0.1-0.5 | emax | [0.1, 0.5] | [0, 1] step 0.01 (101) | [0.929761, 0.933626] | 0.933255 | — | 95 | 11 | 4 | 21.30 | certified |
| emax-0.2-1 | emax | [0.2, 1.0] | [0, 1] step 0.01 (101) | [0.947235, 0.951746] | 0.951457 | — | 164 | 11 | 4 | 34.85 | certified |
