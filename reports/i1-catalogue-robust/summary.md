# OEDBench robust D-maximin catalogue over parameter boxes (#1918)

Environment: `{'source': 'a544927e5d04', 'cpu': 'AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD', 'python': '3.14.6', 'torch': '2.15.0+cpu', 'threads': 1}`
Command: `.venv\Scripts\python.exe benchmarks/oedbench/catalogue_robust.py` (`eps=0.005`, `tol=1e-6`, `max_boxes=16384`, `master="interior"`, `whiten=True`, metric bounds, `log` mode for MM/Exp, 600 s/row)

| id | model | mode | box | grid | [exp(L), exp(U)] | rescore | published | boxes | rounds | support | sec | reason |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| mm-1-10 | michaelis_menten | log | [1.0, 10.0] | 1/200 + pts (201) | [0.973227, 0.978086] | 0.977913 | 0.977990 | 317 | 11 | 4 | 88.04 | certified |
| mm-0.1-1 | michaelis_menten | log | [0.1, 1.0] | 1/200 + pts (202) | [0.836691, 0.840025] | 0.838779 | 0.839248 | 52 | 10 | 10 | 18.29 | certified |
| mm-0.1-10 | michaelis_menten | log | [0.1, 10.0] | 1/200 + pts (202) | [0.790971, 0.794913] | 0.794103 | 0.794550 | 520 | 12 | 5 | 168.22 | certified |
| exp-1-5 | exp_decay | log | [1.0, 5.0] | 1/1000 + pts (1002) | [0.786377, 0.789116] | 0.787328 | 0.787541 | 27 | 7 | 10 | 458.26 | certified |
| exp-1-20 | exp_decay | log | [1.0, 20.0] | 1/1000 + pts (1004) | [0.689505, 0.692164] | 0.689862 | 0.690912 | 50 | 8 | 24 | 424.83 | certified |
| exp-0.5-4 | exp_decay | log | [0.5, 4.0] | 1/1000 + pts (1002) | [0.775923, 0.779399] | 0.777956 | 0.778659 | 34 | 8 | 6 | 234.06 | certified |
| logistic-0_1-0_3 | logistic | direct | [[0.0, 0.0], [1.0, 3.0]] | [-1, 1] step 0.02 (101) | [0.813692, 0.817754] | 0.816427 | — | 807 | 16 | 6 | 143.64 | certified |
| logistic-m0.5_0.5-2_3 | logistic | direct | [[-0.5, 2.0], [0.5, 3.0]] | [-1, 1] step 0.02 (101) | [0.928756, 0.932805] | 0.931472 | — | 346 | 15 | 6 | 67.37 | certified |
| emax-0.1-0.5 | emax | direct | [0.1, 0.5] | [0, 1] step 0.01 (101) | [0.929761, 0.933626] | 0.933255 | — | 95 | 11 | 4 | 15.64 | certified |
| emax-0.2-1 | emax | direct | [0.2, 1.0] | [0, 1] step 0.01 (101) | [0.947235, 0.951746] | 0.951457 | — | 164 | 11 | 4 | 26.84 | certified |
