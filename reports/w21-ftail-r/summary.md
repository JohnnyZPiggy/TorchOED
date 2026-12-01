# §154 F/t survival vs R (#712)

Frozen 960 F points + 72 t points; one R dispatch. R log tails are committed unchanged; points below log(1e-290) are SKIPPED_UNDERFLOW. Claims: relative 1e-12 at total df<=200, 1e-10 at total df<=10000; larger df reported without a claim. No held-out cases or tuning.

Run 46698460186; source 0390c72a8d27b5cf188709e351c0b1164f7c509a; versions {'R': 'R version 4.5.2 (2025-10-31)', 'Python': '3.14.6 | packaged by Anaconda, Inc. | (main, Jul  9 2026, 14:29:05) [MSC v.1942 64 bit (AMD64)]', 'torch': '2.15.0+cpu'}.

| band | points | within claim | skipped | worst relative | location |
|---|---|---|---|---|---|
| F df<=200 | 768 | 712 | 56 | 8.569049032155586e-14 | {'d1': 100.0, 'd2': 100.0, 'value': 10000.0} |
| F 200<df<=10000 | 96 | 55 | 41 | 6.781926434838255e-13 | {'d1': 1.0, 'd2': 1000.0, 'value': 2.5} |
| F df>10000 | 96 | 0 | 42 | 6.08415843715217e-11 | {'d1': 1.0, 'd2': 10000.0, 'value': 2.5} |
| t nu=0.5 | 9 | 9 | 0 | 1.5145766722543127e-15 | {'d1': 1.0, 'd2': 0.5, 'value': 100.0} |
| t nu=1.0 | 9 | 9 | 0 | 1.559198721353099e-15 | {'d1': 1.0, 'd2': 1.0, 'value': 100000000.0} |
| t nu=1.5 | 9 | 9 | 0 | 2.9328330677585758e-15 | {'d1': 1.0, 'd2': 1.5, 'value': 10.0} |
| t nu=2.0 | 9 | 9 | 0 | 1.4889251249293256e-15 | {'d1': 1.0, 'd2': 2.0, 'value': 10000.0} |
| t nu=3.0 | 9 | 9 | 0 | 3.997707949091947e-15 | {'d1': 1.0, 'd2': 3.0, 'value': 100000000.0} |
| t nu=7.25 | 9 | 9 | 0 | 1.8528686372184163e-14 | {'d1': 1.0, 'd2': 7.25, 'value': 100000000.0} |
| t nu=30.0 | 9 | 9 | 0 | 2.8796590602818906e-14 | {'d1': 1.0, 'd2': 30.0, 'value': 10000.0} |
| t nu=300.0 | 9 | 7 | 2 | 7.635195622685538e-14 | {'d1': 1.0, 'd2': 300.0, 'value': 100.0} |

Spot: d1=d2=1, f=1e12; closed=(2/pi)*atan(1/sqrt(f))=6.366197723673692e-07; TorchOED=6.36619772367369e-07; relative error=3.3262906055543846e-16.

Reproduce: python reports/w21-ftail-r/run.py. Byte identity and measured Python wall time are recorded in the final-SHA handoff; results and this summary exclude nondeterministic timing. Runtime.json and sessionInfo.txt are the unmodified R workflow artifact records.
