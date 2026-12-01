# CPU PRE/POST solve measurements (#752)

Frozen PRE 1a9a170f28223180f77cd7a7cc68e56b1d1eb340 and POST 6222fd823b7b95f50b2cf0bb8c8daabe0fe1f99d; three alternating PRE/POST rounds, m=100000, seed=0, default tol. No source, driver, tolerance or thread edits. Commands ran at each checkout root.

Environment: {'Python': '3.14.6 | packaged by Anaconda, Inc. | (main, Jul  9 2026, 14:29:05) [MSC v.1942 64 bit (AMD64)]', 'torch': '2.15.0+cpu', 'torch_threads': 1, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'initial_load': {'utc': '2026-12-01T18:53:00.449538+00:00', 'cpu': {'Name': 'AMD Ryzen 7 4800H with Radeon Graphics         ', 'NumberOfCores': 8, 'NumberOfLogicalProcessors': 16, 'LoadPercentage': 68}}, 'adapter': 'task-owned Windows resource.getrusage backed by GetProcessMemoryInfo, RSS only; unchanged from #709', 'pins': {'PRE': '1a9a170f28223180f77cd7a7cc68e56b1d1eb340', 'POST': '6222fd823b7b95f50b2cf0bb8c8daabe0fe1f99d'}}. Machine load is the Win32_Processor LoadPercentage property queried before each command; exact timestamps and CPU records are in results.json. The local analysis/Studio test run finished before these measurements began.

| round | side | start CPU load % | status | seconds | iterations | seconds/iteration | certificate | value |
|---|---|---|---|---|---|---|---|---|
| 1 | PRE | 68 | PASS | 102.48744470003294 | 5821 | 0.017606501408698322 | 0.9999999990064342 | -7.949527497485519 |
| 1 | POST | 76 | PASS | 320.92063790000975 | 5740 | 0.055909518797911104 | 0.9999999990124886 | -7.949527497485521 |
| 2 | PRE | 71 | PASS | 123.62364199996227 | 5821 | 0.02123752654182482 | 0.9999999990064342 | -7.949527497485519 |
| 2 | POST | 51 | PASS | 207.05253829999128 | 5740 | 0.03607187078397061 | 0.9999999990124886 | -7.949527497485521 |
| 3 | PRE | 62 | PASS | 166.0289005000377 | 5821 | 0.02852240173510354 | 0.9999999990064342 | -7.949527497485519 |
| 3 | POST | 96 | PASS | 247.43488830002025 | 5740 | 0.04310712339721607 | 0.9999999990124886 | -7.949527497485521 |

Median seconds per iteration: PRE=0.02123752654182482; POST=0.04310712339721607; POST/PRE=2.0297619552032877.

## CPU forms at POST

| m | form | median seconds | repeats seconds | sum(d) | max(d) | argmax(d) | trace relative error |
|---|---|---|---|---|---|---|---|---|
| 100000 | a | 0.01464860001578927 | [0.01076240005204454, 0.01464860001578927, 0.02284180000424385] | 999999.9999999979 | 49.25794319033668 | 35302 | 2.0954757928848267e-15 |
| 100000 | b | 0.027275200001895428 | [0.025371899944730103, 0.03371840005274862, 0.027275200001895428] | 999999.9999999979 | 49.25794319033668 | 35302 | 2.0954757928848267e-15 |
| 100000 | c | 0.05090380000183359 | [0.03639580000890419, 0.05382059997646138, 0.05090380000183359] | 999999.9999999979 | 49.25794319033669 | 35302 | 2.0954757928848267e-15 |
| 100000 | d | 0.017162200005259365 | [0.01587679999647662, 0.017162200005259365, 0.0270924000069499] | 999999.9999999979 | 49.25794319033668 | 35302 | 2.0954757928848267e-15 |
| 1000000 | a | 0.20544829999562353 | [0.20544829999562353, 0.19910670001991093, 0.21232970000710338] | 10000000.000000097 | 50.994075816412675 | 900397 | 9.685754776000977e-15 |
| 1000000 | b | 0.32352909998735413 | [0.2822326000314206, 0.3262659999891184, 0.32352909998735413] | 10000000.000000097 | 50.994075816412675 | 900397 | 9.685754776000977e-15 |
| 1000000 | c | 0.38923419994534925 | [0.38923419994534925, 0.4981398999807425, 0.38428790000034496] | 10000000.000000097 | 50.99407581641269 | 900397 | 9.685754776000977e-15 |
| 1000000 | d | 0.1869921999750659 | [0.1975603000028059, 0.1853967000497505, 0.1869921999750659] | 10000000.000000097 | 50.99407581641268 | 900397 | 9.685754776000977e-15 |

Checks: {'PASS': 17, 'FAIL': 0}. Trace threshold 1e-9; PRE/POST value relative threshold 1e-12; certificates require beta>=1-1e-9. Raw driver JSON lines, stderr and machine load are preserved in results.json. Results as-is; the Architect decides any follow-up. No interpretation beyond these numbers.
