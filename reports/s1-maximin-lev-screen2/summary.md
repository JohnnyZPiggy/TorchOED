# Pre-registered Predictions — §332 Lazy Leverage Screening on S1 (#2346)

- **P1:** head `screened` equals main `screened` on both cases, and `ratio_bound_certified` equal to 1e-12. → **HIT**
- **P2:** on S1-M2 A, ℓ is computed for ≤ 20 % of the candidates main computes it for. → **HIT** (72286/1063368 = 6.80 %)
- **P3:** S1-M2 A wall head / `f2d098ee` ≤ 1.01. → **MISS** (46.384 / 45.449 = 1.021×)

## Environment
- CPU: AMD Ryzen 7 4800H with Radeon Graphics | Python 3.14.6 | torch 2.15.0+cpu | threads=1
- Pre SHA: `f2d098eeaa5864348ef5b5613234dc93484a39ba` | Main SHA: `13ce3310a377df713b4c063bcd25481f7b70a567` | Head SHA: `e03fef550cee20fbcf6ae75f3eb7019a8dfa43e0`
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
| Case | Mode | wall (s) | CPU (s) | iters | screened | ℓ computed | ratio_bound_certified | reason |
|---|---|---:|---:|---:|---:|---:|---:|---|
| S1-M1_I | pre | 11.336 | 11.250 | 46 | 0 | — | 0.999999776083 | certified |
| S1-M1_I | main | 11.783 | 11.703 | 46 | 6711 | 100001 | 0.999999776083 | certified |
| S1-M1_I | head | 11.493 | 11.422 | 46 | 6711 | 6949 | 0.999999776083 | certified |
| S1-M2_A | pre | 45.449 | 45.047 | 64 | 0 | — | 0.999999212793 | certified |
| S1-M2_A | main | 49.195 | 48.875 | 64 | 70372 | 1063368 | 0.999999212793 | certified |
| S1-M2_A | head | 46.384 | 46.188 | 64 | 70372 | 72286 | 0.999999212793 | certified |

## Next change to try
- Restrict §332 (b) to non-certified-inactive scenarios once [Math] #2342 Q1 supplies a non-vacuous inactivity certificate.

## Report file LF SHA-256
- `run.py`: `c0a92c27ddc66c132f3524a4ec2b07e7b32536e6410169cf62fd7d9342e6e22d`
- `results.json`: `ef455cdc3ece579f0180a70f8d5da2c1bf2657ac52f18ce2abdff818cccac2c1`
