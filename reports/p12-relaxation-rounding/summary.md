# P12 continuous relaxation and discrete rounding

Run `python examples/p12_relaxation_rounding.py` with TorchOED importable from the checkout. Baseline `9a33efff05b6518919bef05f3baad8152969ffbf`, AMD Ryzen 7 4800H with Radeon Graphics         , Windows-11-10.0.26300-SP0 3.14.6 2.15.0+cpu, one Torch thread. Forty Adam steps used learning rate 0.05 from θ = 2.

The bound column gives the §151 rounding ε or the exact solver's published efficiency lower bound.

| n | Method | D-efficiency | Bound | Loss |
|---:|---|---:|---:|---:|
| 5 | Rounded relaxation, replication allowed (`efficient_rounding`) | 0.952440631181 | 0.6 | 0.112490161228 |
| 5 | Exact, no repeats (`optimal_design`) | 0.92996552942 | 0.929862270639 | 0.170655886673 |
| 10 | Rounded relaxation, replication allowed (`efficient_rounding`) | 0.990578174668 | 0.9 | 0.146737765101 |
| 10 | Exact, no repeats (`optimal_design`) | 0.899362216893 | 0.899262356154 | 0.137609487244 |
| 20 | Rounded relaxation, replication allowed (`efficient_rounding`) | 0.997409964173 | 0.9 | 0.12670354624 |
| 20 | Exact, no repeats (`optimal_design`) | 0.783307304365 | 0.78322032979 | 0.142847247005 |
| 50 | Rounded relaxation, replication allowed (`efficient_rounding`) | 0.99959450226 | 0.96 | 0.130191215501 |
| 50 | Exact, no repeats (`optimal_design`) | — | — | N/A — no-repeat exact design needs n ≤ m = 41 |

Exact rows select n distinct candidates; rounded rows allow repeated candidates, so the two D-efficiencies are not comparable as solver quality.

Candidate counts (zero-based):

~~~text
counts(5, Rounded relaxation)=[(0, 1), (20, 2), (40, 2)]
counts(5, Exact, no repeats)=[(0, 1), (1, 1), (20, 1), (21, 1), (40, 1)]
counts(10, Rounded relaxation)=[(0, 4), (20, 3), (40, 3)]
counts(10, Exact, no repeats)=[(0, 1), (1, 1), (2, 1), (18, 1), (19, 1), (20, 1), (21, 1), (38, 1), (39, 1), (40, 1)]
counts(20, Rounded relaxation)=[(0, 6), (20, 7), (40, 7)]
counts(20, Exact, no repeats)=[(0, 1), (1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (17, 1), (18, 1), (19, 1), (20, 1), (21, 1), (22, 1), (23, 1), (24, 1), (35, 1), (36, 1), (37, 1), (38, 1), (39, 1), (40, 1)]
counts(50, Rounded relaxation)=[(0, 16), (20, 17), (40, 17)]
~~~

The rounded design's counts are piecewise constant in θ, while its downstream loss still depends on θ through the features and normalization. Rounded loss gradients use central differences with h = 1e-3.

~~~text
theta=3.62470118931, layer gradient=-0.0680148211477
rounded loss gradient(5)=-0.0576786026001
rounded loss gradient(10)=-0.0752388399776
rounded loss gradient(20)=-0.0649664238349
rounded loss gradient(50)=-0.0667547036911
wall=4.515 s
~~~
