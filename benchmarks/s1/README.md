# Frozen S1 Solver-Level Benchmark Cases

Purpose: provide fixed, deterministic float64 inputs for solver-level performance baselines (`approximate_design` and `maximin_design`) so later S1 optimizations compare against identical inputs and equal certificate tolerances.

| Case | Kind | Shape | Seed | SHA-256 |
|---|---|---|---:|---|
| S1-A1 | `approximate_design` | `(10000, 10)` | `261001` | `89f313aa5d370aa1f9cffff21970fc551971548dce8f7a4d446373e2909cf5b2` |
| S1-A2 | `approximate_design` | `(100000, 10)` | `261002` | `c0185ac373259cbb00383eec02cfc9e2623d31401299fe861d554c56e76c39cf` |
| S1-A3 | `approximate_design` | `(1000000, 10)` | `261003` | `428bcc015dcc32ce756eeff98569cb55c2bff5a15683c11e3b3b423cac0222a2` |
| S1-M1 | `maximin_design` | `(60, 100001, 2)` | deterministic | `768edd62d738a5fb7efa4f9d52dd9962486ea31a8ed5c44f890bedc721e9b394` |
| S1-M2 | `maximin_design` | `(60, 1000001, 2)` | deterministic | `1329b840d2f80b843d62d88f4e294e4e32a916c57bf3a6cff2e3cec834ed32da` |

Verify with `python benchmarks/s1/cases.py --check`.

Frozen 2026-12-17 by the Architect; never tuned against; changes need an Architect decision recorded in Issue #83.
