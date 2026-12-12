# #1542 resumed A/D screening and mirror — BLOCKED

Combined checkpoint: 21 PASS-tagged rows (13 prior, 8 newly archived), 5 unfinished.
The assignment disappeared at 20:57:32 UTC. The latest final download failed. All eight preserved checkpoints were individually verified, committed and pushed before assignment loss.
NVIDIA L4, driver 580.82.07. Run 2 Python 3.13.18, torch 2.14.1+cu130, CUDA 13.0, 12 CPU threads. CLI 0.7.4.
Run 2 CU 1.01 displayed / 1.16 conservative. Task total 1.82 / 2.30 CU. December approximately 124.30 CU on the conservative ledger. Balance 176.11.
Authenticated cleanup confirmed zero sessions, zero assignments and 0.00 CU/hr.

|Comparison|Row (m, seed, criterion, method, screen, device)|Relative value delta|Same-run speedup|Agreement|
|---|---|---:|---:|---|
|screen|[1000000, 0, 'A', 'multiplicative', 10, 'cuda']|1.05899e-15|16.3806|True|
|device|[1000000, 0, 'A', 'multiplicative', 10, 'cuda']|0|—|True|
|screen|[1000000, 0, 'A', 'away', 10, 'cuda']|5.82446e-15|4.18229|True|
|device|[1000000, 0, 'A', 'away', 10, 'cuda']|1.23549e-15|—|True|
|screen|[1000000, 1, 'A', 'multiplicative', 10, 'cuda']|0|25.2236|True|
|screen|[1000000, 1, 'A', 'away', 10, 'cuda']|1.61411e-15|3.87291|True|
|screen|[1000000, 2, 'A', 'multiplicative', 10, 'cuda']|0|25.7048|True|
|screen|[1000000, 2, 'A', 'away', 10, 'cuda']|2.04833e-15|4.98346|True|
|screen|[10000000, 0, 'A', 'away', 10, 'cuda']|6.48017e-15|24.6127|True|
|device|[1000000, 0, 'D', 'multiplicative', 10, 'cuda']|1.28038e-16|0.0873366|True|
|device|[1000000, 0, 'D', 'away', 10, 'cuda']|2.56076e-16|0.138741|True|

Full row table and timing are in results.json. Cross-run observations have no same-host timing ratio.

Next change to try: review the five unfinished rows and existing per-row checkpoint evidence before an authorized follow-up.
