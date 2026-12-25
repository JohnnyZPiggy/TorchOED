# Summary — §333 Scenario Inactivity Certificate (#2354)

- **Git SHA:** `61287875d187fd43c9be3e64d6c558d2738d789c` | `src/` and `tests/` equal `main` at branch point (`8d6218b0`).
- **Env:** AMD Ryzen 7 4800H with Radeon Graphics | Python 3.14.6 | torch 2.15.0+cpu | threads=1
- **Command:** `reports/s1-maximin-inactive-cert/run.py` | wall=149.07 s | CPU=141.48 s
- **Frozen check:** `S1-A1 shape=(10000, 10) seed=261001 sha256=89f313aa5d370aa1f9cffff21970fc551971548dce8f7a4d446373e2909cf5b2 [MISMATCH]
S1-A2 shape=(100000, 10) seed=261002 sha256=c0185ac373259cbb00383eec02cfc9e2623d31401299fe861d554c56e76c39cf [MISMATCH]
S1-A3 shape=(1000000, 10) seed=261003 sha256=428bcc015dcc32ce756eeff98569cb55c2bff5a15683c11e3b3b423cac0222a2 [MISMATCH]
S1-M1 shape=(60, 100001, 2) seed=None sha256=768edd62d738a5fb7efa4f9d52dd9962486ea31a8ed5c44f890bedc721e9b394 [MISMATCH]
S1-M2 shape=(60, 1000001, 2) seed=None sha256=1329b840d2f80b843d62d88f4e294e4e32a916c57bf3a6cff2e3cec834ed32da [MISMATCH]
ERROR: S1-A1 expected 3f8427585f3a41fd433d55c66dc1550b24b8ff3dd7dee37374948c1d3532f7b5, got 89f313aa5d370aa1f9cffff21970fc551971548dce8f7a4d446373e2909cf5b2
ERROR: S1-A2 expected d882789e90b2153a44a68b5d36a4c666009366ed46721a433419a221d3a067c9, got c0185ac373259cbb00383eec02cfc9e2623d31401299fe861d554c56e76c39cf
ERROR: S1-A3 expected c0f1d58a3f256ed85c3c0ae05ad0f9f080a67e67493a91c3269506b451ad14a3, got 428bcc015dcc32ce756eeff98569cb55c2bff5a15683c11e3b3b423cac0222a2
ERROR: S1-M1 expected fac1da0b640bf8e42ba7ed41dc3a9e0dff9f775a909a413f493747205b387a6f, got 768edd62d738a5fb7efa4f9d52dd9962486ea31a8ed5c44f890bedc721e9b394
ERROR: S1-M2 expected ac8c18711be6607188b509b2845d95a3a196d9f685f8009b4a4210ee3d7166f6, got 1329b840d2f80b843d62d88f4e294e4e32a916c57bf3a6cff2e3cec834ed32da` (exit 1)
- **Normalizer:** `maximin_design(F[k:k+1], 'A', method='interior', screen=False)`

## Pre-registered predictions
- **P1:** → **HIT** (cert_viol=0, scr_viol=0)
- **P2:** → **MISS** (0/60)
- **P3:** → **MISS** (64468/64468 = 1.000×)
- **P4:** → **MISS** (0/123 = 0.00%)

## S1 results
| Case | K | m | E | C²/S | T | cert | §332 | res §332 | min rel λ_min | reason | wall (s) | cpu (s) | choices |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| S1-M1_A | 60 | 100001 | 1.161e-04 | 1.645114 | 1.645230 | 0 | 6819 | 6819 | -163.985 | certified | 13.37 | 13.33 | `{}` |
| S1-M2_A | 60 | 1000001 | 4.269e-04 | 1.644804 | 1.645231 | 0 | 64468 | 64468 | -287.852 | certified | 98.53 | 98.08 | `{}` |

## Random instances by (K, ε)
| K | ε | n | cert | strict inact | cert∩inact | frac | §332 | res §332 | min rel λ_min |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 1e-02 | 24 | 0 | 6 | 0 | 0.0% | 1237 | 1237 | -113.264 |
| 3 | 1e-03 | 24 | 0 | 6 | 0 | 0.0% | 1358 | 1358 | -56.161 |
| 3 | 1e-04 | 24 | 0 | 6 | 0 | 0.0% | 1396 | 1396 | -17.059 |
| 5 | 1e-02 | 18 | 0 | 22 | 0 | 0.0% | 792 | 792 | -94.414 |
| 5 | 1e-03 | 18 | 0 | 22 | 0 | 0.0% | 894 | 894 | -49.199 |
| 5 | 1e-04 | 18 | 0 | 22 | 0 | 0.0% | 919 | 919 | -27.244 |
| 10 | 1e-02 | 18 | 0 | 95 | 0 | 0.0% | 629 | 629 | -112.965 |
| 10 | 1e-03 | 18 | 0 | 95 | 0 | 0.0% | 729 | 729 | -72.127 |
| 10 | 1e-04 | 18 | 0 | 95 | 0 | 0.0% | 749 | 749 | -47.338 |

## Next change to try
- Do NOT start an `src` task for §333: P2 and P3 did not both hit on S1-M2 A; investigate tighter outer bounds (e.g. QCQP in #2342).

## LF SHA-256
- `run.py`: `a58d9f025da67d41adbef1c6d856feb68e7ed5ac91d143e3ce0041666f61d043`
- `results.json`: `9522a6f6843c7f8b13484cf46dec0ecea0b311bc9e2a0378dccd37b4504bca9a`
