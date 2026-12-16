# Phase S RQ2 / P16 §288 Counterexample Run (#2035)

`discrete_graph_information` handled zero-probability F1 cells cleanly with no exception; all 3/3 pre-registered predictions HIT.

| F1 N | n_L (obs, do(Y), do(X)) | n* (obs, do(Y), do(X)) | I(n_L) | I* | I(n_L)/I* |
|---:|---|---|---:|---:|---:|
| 1 | (0, 1, 0) | (0, 0, 1) | 0.3119162313 | 0.3643835651 | 0.8560107017 |
| 2 | (0, 2, 0) | (0, 1, 1) | 0.4834701584 | 0.5123271921 | 0.9436746008 |
| 3 | (0, 3, 0) | (0, 0, 3) | 0.5778248184 | 0.5952611578 | 0.9707080847 |
| 4 | (0, 4, 0) | (0, 1, 3) | 0.6297198814 | 0.6393098681 | 0.9849994703 |
| 5 | (0, 5, 0) | (0, 2, 3) | 0.6582621660 | 0.6635366587 | 0.9920509401 |
| 6 | (0, 6, 0) | (0, 3, 3) | 0.6739604226 | 0.6768613935 | 0.9957140842 |

| F2 N (200 inst, seed 2030) | frac(ratio < 0.9) | min ratio | mean ratio | §288(c) violations |
|---:|---:|---:|---:|---:|
| 1 | 0.845 (169/200) | 0.795228 | 0.869192 | 0 |
| 2 | 0.005 (1/200) | 0.899176 | 0.945544 | 0 |
| 3 | 0.000 (0/200) | 0.938154 | 0.969820 | 0 |
| 4 | 0.000 (0/200) | 0.965548 | 0.984858 | 0 |

- **P1 (HIT):** F1 at N = 1 gave ratio 0.8560107017 (within 1e-9 of §288 (a)) with unique n_L = {do(Y)} and n* = {do(X)}.
- **P2 (HIT):** F1 at N = 6 reached ratio 0.995714 >= 0.9 at the §288 (c) threshold N_0 = 6.
- **P3 (HIT):** Zero violations of the §288 (c) lower bound occurred across all 6 F1 and 800 F2 (instance, N) evaluations.
