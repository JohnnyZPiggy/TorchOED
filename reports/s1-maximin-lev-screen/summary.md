# Pre-registered Predictions — §332 Leverage Screening on S1 (#2339)

- **P1:** at head, final `screened` ≥ 1 on S1-M2 A (base: 0). → **HIT** (head=70372, base=0)
- **P2:** at head, final `screened` ≥ 10 % of m on S1-M2 A. → **MISS** (70372/1000001 = 7.04 %)
- **P3:** `reason == "certified"` on both cases at head, and `ratio_bound_certified` head ≥ base − 1e-7. → **HIT**
- **P4:** S1-M2 A wall head/base ≤ 1.05. → **MISS** (48.62 / 45.46 = 1.070×)

## Environment
- CPU: AMD Ryzen 7 4800H with Radeon Graphics | Python 3.14.6 | torch 2.15.0+cpu | threads=1
- Base SHA: `f2d098eeaa5864348ef5b5613234dc93484a39ba` | Head SHA: `a7274ba23907635f77f84f6d687e610397b2119a`
- Frozen check: `S1-A1 shape=(10000, 10) seed=261001 sha256=89f313aa5d370aa1f9cffff21970fc551971548dce8f7a4d446373e2909cf5b2 [MISMATCH]
S1-A2 shape=(100000, 10) seed=261002 sha256=c0185ac373259cbb00383eec02cfc9e2623d31401299fe861d554c56e76c39cf [MISMATCH]
S1-A3 shape=(1000000, 10) seed=261003 sha256=428bcc015dcc32ce756eeff98569cb55c2bff5a15683c11e3b3b423cac0222a2 [MISMATCH]
S1-M1 shape=(60, 100001, 2) seed=None sha256=768edd62d738a5fb7efa4f9d52dd9962486ea31a8ed5c44f890bedc721e9b394 [MISMATCH]
S1-M2 shape=(60, 1000001, 2) seed=None sha256=1329b840d2f80b843d62d88f4e294e4e32a916c57bf3a6cff2e3cec834ed32da [MISMATCH]
ERROR: S1-A1 expected 3f8427585f3a41fd433d55c66dc1550b24b8ff3dd7dee37374948c1d3532f7b5, got 89f313aa5d370aa1f9cffff21970fc551971548dce8f7a4d446373e2909cf5b2
ERROR: S1-A2 expected d882789e90b2153a44a68b5d36a4c666009366ed46721a433419a221d3a067c9, got c0185ac373259cbb00383eec02cfc9e2623d31401299fe861d554c56e76c39cf
ERROR: S1-A3 expected c0f1d58a3f256ed85c3c0ae05ad0f9f080a67e67493a91c3269506b451ad14a3, got 428bcc015dcc32ce756eeff98569cb55c2bff5a15683c11e3b3b423cac0222a2
ERROR: S1-M1 expected fac1da0b640bf8e42ba7ed41dc3a9e0dff9f775a909a413f493747205b387a6f, got 768edd62d738a5fb7efa4f9d52dd9962486ea31a8ed5c44f890bedc721e9b394
ERROR: S1-M2 expected ac8c18711be6607188b509b2845d95a3a196d9f685f8009b4a4210ee3d7166f6, got 1329b840d2f80b843d62d88f4e294e4e32a916c57bf3a6cff2e3cec834ed32da` (exit 1)

## Results
| Case | Mode | wall (s) | CPU (s) | iters | screened | §332 rounds | min stat/√Bl | ratio_bound_certified | worst_eff_lo | reason |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| S1-M1_I | base | 11.462 | 11.391 | 46 | 0 | [] | — | 0.999999776083 | 0.617169858389 | certified |
| S1-M1_I | head | 11.729 | 11.703 | 46 | 6711 | [6711] | 0.7760 | 0.999999776083 | 0.617169858389 | certified |
| S1-M2_A | base | 45.463 | 45.094 | 64 | 0 | [] | — | 0.999999212793 | 0.607817513298 | certified |
| S1-M2_A | head | 48.623 | 48.438 | 64 | 70372 | [70372, 0] | 1.1661 | 0.999999212793 | 0.607817513298 | certified |

## Next change to try
- Certify inactive scenarios to restrict the max over k in §332 (b) and tighten the gap term √(G · max_k ℓ_{k,i}) ([Math] #2342).

## Report file LF SHA-256
- `run.py`: `d90dbca6a0e3b0f1a2c06dcbd03e88d9e046737232b830b519ff63a5cc315e37`
- `results.json`: `7faaec0886a2e513a2e296e7876ec3f06ae505b35a95ccf4537c49e48310682a`
