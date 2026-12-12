# #1542 A/D screening and mirror — BLOCKED

Rows: {'PASS': 13, 'RUNNING': 1, 'NOT_RUN': 12}. NVIDIA L4, driver 580.82.07.
Environment: {'python': '3.13.18', 'torch': '2.14.1+cu130', 'cuda': '13.0', 'threads': 12, 'cpu': 'Intel(R) Xeon(R) CPU @ 2.20GHz'}. CLI 0.7.4.

|Criterion|m|Seed|Method|Screen|Device|State|Seconds|Iterations|Bound|
|---|---:|---:|---|---:|---|---|---:|---:|---:|
|A|1000000|0|multiplicative|10|cuda|PASS|6.008620030000003|5830|0.9999990003213617|
|A|1000000|0|multiplicative|0|cuda|PASS|98.42483511|5830|0.9999990003214185|
|A|1000000|0|away|10|cuda|PASS|7.988154828000006|4212|0.9999990103871573|
|A|1000000|0|away|0|cuda|PASS|33.40876766299999|4212|0.9999990103871634|
|A|1000000|1|multiplicative|10|cuda|PASS|8.64266268|12921|0.9999990001314893|
|A|1000000|1|multiplicative|0|cuda|PASS|217.99897835299998|12921|0.9999990001314891|
|A|1000000|1|away|10|cuda|PASS|5.596222171000022|2724|0.9999990841970666|
|A|1000000|1|away|0|cuda|PASS|21.67367746700006|2724|0.9999990841970675|
|A|1000000|2|multiplicative|10|cuda|PASS|15.412068550999948|23483|0.9999990001433244|
|A|1000000|2|multiplicative|0|cuda|PASS|396.164890752|23483|0.9999990001433248|
|A|1000000|2|away|10|cuda|PASS|15.83764235800004|9958|0.9999990485099322|
|A|1000000|2|away|0|cuda|PASS|78.92619928400006|9958|0.9999990485099314|
|A|10000000|0|multiplicative|10|cuda|PASS|36.677260050000086|40805|0.9999990000280372|
|A|10000000|0|multiplicative|0|cuda|RUNNING||||
|A|10000000|0|away|10|cuda|NOT_RUN||||
|A|10000000|0|away|0|cuda|NOT_RUN||||
|A|1000000|0|multiplicative|10|cpu|NOT_RUN||||
|A|1000000|0|away|10|cpu|NOT_RUN||||
|D|1000000|0|multiplicative|10|cuda|NOT_RUN||||
|D|1000000|0|multiplicative|10|cpu|NOT_RUN||||
|D|1000000|0|away|10|cuda|NOT_RUN||||
|D|1000000|0|away|10|cpu|NOT_RUN||||
|D|1000000|0|mirror|0|cuda|NOT_RUN||||
|D|1000000|0|mirror|0|cpu|NOT_RUN||||
|A|1000000|0|mirror|0|cuda|NOT_RUN||||
|A|1000000|0|mirror|0|cpu|NOT_RUN||||

|Comparison|Row (m, seed, criterion, method, screen, device)|Relative delta|Speedup|Passed|
|---|---|---:|---:|---|
|screen|[1000000, 0, 'A', 'multiplicative', 10, 'cuda']|1.05899e-15|16.381|True|
|screen|[1000000, 0, 'A', 'away', 10, 'cuda']|5.82446e-15|4.1823|True|
|screen|[1000000, 1, 'A', 'multiplicative', 10, 'cuda']|0|25.224|True|
|screen|[1000000, 1, 'A', 'away', 10, 'cuda']|1.61411e-15|3.8729|True|
|screen|[1000000, 2, 'A', 'multiplicative', 10, 'cuda']|0|25.705|True|
|screen|[1000000, 2, 'A', 'away', 10, 'cuda']|2.04833e-15|4.9835|True|

Checkpoint SHA-256 verified: True. Pushed before explicit stop: False. Driver exit verified: False.
CU: 0.81 displayed, 1.14 conservative. December approximately 123.14 CU using #83's approximate baseline. Balance 177.12.
Colab runtime released: yes by authenticated readback. Zero assignments and 0.00 CU/hr.
Next change to try: review the measured agreement checks and any unfinished rows before another run.
