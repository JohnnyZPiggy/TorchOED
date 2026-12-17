# Frozen S1 Solver-Level Benchmark Cases

Purpose: provide fixed, deterministic float64 inputs for solver-level performance baselines (`approximate_design` and `maximin_design`) so later S1 optimizations compare against identical inputs and equal certificate tolerances.

| Case | Kind | Shape | Seed | SHA-256 |
|---|---|---|---:|---|
| S1-A1 | `approximate_design` | `(10000, 10)` | `261001` | `3f8427585f3a41fd433d55c66dc1550b24b8ff3dd7dee37374948c1d3532f7b5` |
| S1-A2 | `approximate_design` | `(100000, 10)` | `261002` | `d882789e90b2153a44a68b5d36a4c666009366ed46721a433419a221d3a067c9` |
| S1-A3 | `approximate_design` | `(1000000, 10)` | `261003` | `c0f1d58a3f256ed85c3c0ae05ad0f9f080a67e67493a91c3269506b451ad14a3` |
| S1-M1 | `maximin_design` | `(60, 100001, 2)` | deterministic | `fac1da0b640bf8e42ba7ed41dc3a9e0dff9f775a909a413f493747205b387a6f` |
| S1-M2 | `maximin_design` | `(60, 1000001, 2)` | deterministic | `ac8c18711be6607188b509b2845d95a3a196d9f685f8009b4a4210ee3d7166f6` |

Hashes are defined on Linux x86-64 (Windows torch 2.15.0+cpu produces different randn/exp bytes). Verify with `python benchmarks/s1/cases.py --check`.

Frozen 2026-12-17 by the Architect; never tuned against; changes need an Architect decision recorded in Issue #83.
