# TorchOED modular scientific-computing architecture

**Scientist decision · 2026-12-09 · Authorized for execution by the Architect.**

Purpose: make TorchOED a maintainable, composable, PyTorch-native scientific computing engine. Separate mathematical criteria, reusable tensor operations, optimization algorithms, optimality certificates and hardware execution. Use the W24 consolidation and subsequent feature tasks to perform incremental, behavior-preserving migrations.

## 1. Target directory structure

The following is the target internal layout. The Architect owns the exact file boundaries after inspecting the current main and the actual import graph. Populate each package with working implementations as its migration is accepted.

```text
src/torchoed/
├── __init__.py                 # stable public API and version
├── _validation.py             # public input-boundary helpers
├── operators/
│   ├── __init__.py
│   ├── information.py          # exact/weighted information, Gram/Fisher operations
│   ├── low_rank.py             # rank-one / rank-k updates, shared exchange identities
│   ├── projections.py          # simplex and spectraplex projections
│   └── spectral.py             # shared factorization and spectral primitives
├── criteria/
│   ├── __init__.py             # existing torchoed.criteria imports remain valid
│   ├── optimality.py           # D/A/I/E/c/G/V objectives and sensitivities
│   └── kiefer.py              # generalized Phi_q when its gate is verified
├── certificates/
│   ├── __init__.py
│   ├── finite.py               # finite-candidate equivalence and duality bounds
│   ├── continuous.py           # Bernstein/Taylor enclosures: box, ball, simplex
│   ├── robust.py               # maximin bounds, local normalizers, parameter boxes
│   └── rounding.py             # certified approximate-to-exact conversion
├── solvers/
│   ├── __init__.py
│   ├── approximate.py          # D/A/I dispatch and weighted-design search
│   ├── frank_wolfe.py           # pairwise / away-step and exact line searches
│   ├── multiplicative.py        # monotone multiplicative updates
│   ├── extragradient.py         # E-optimal and adaptive variants
│   ├── mirror_prox.py           # entropic primal-dual optimization
│   ├── exact.py                 # Fedorov and k-exchange search
│   ├── structured.py            # block / split-plot / nested / strip-plot search
│   └── gradient.py              # projected Adam and future verified methods
├── backends/
│   ├── __init__.py
│   └── torch_native.py          # common CPU/CUDA execution where a shared boundary exists
├── approximate.py              # compatibility entry point for legacy module imports
├── continuous.py               # continuous-design orchestration / public entry points
├── robust.py                   # robust-design orchestration / public entry points
├── bayes.py                    # Bayesian EIG and design orchestration
├── d_optimal_design.py          # exact and industrial design public orchestration
├── information.py               # diagnostics, power, and compatibility entry points
├── exchange.py                  # existing exchange public entry points
├── k2_exchange.py
├── two_swap.py
├── choice.py
├── analysis.py
├── features.py
├── factorial.py
├── blocks.py
├── crossover.py
└── sampling.py
```

A file name in the tree is a responsibility, not an obligation to introduce a separate abstraction. Combine closely related implementations when that is simpler; split when a verified algorithm or shared operation has a clear owner. Add optional CUDA/Triton/ROCm backend files at their own approved P5 gates, following the existing reuse-first and measured-gap policy. Keep Studio, MCP, R bridge and benchmarks at their existing package boundaries.

## 2. Responsibility and dependency rules

- **Operators:** tensor operations, factorization, low-rank updates, sensitivities shared by multiple methods, projections, tiled reductions. Keep device/dtype explicit through tensors and use native PyTorch primitives by default.
- **Criteria:** mathematical objective definitions and criterion-specific derivatives. One canonical implementation for each convention, normalization and sign.
- **Certificates:** evaluation from a supplied design and the required reference values or dual variables. Reference-design computation belongs to solver/orchestration code; pass its results into the certificate evaluator. Preserve the exact meaning of finite, continuous, robust, and Monte Carlo bounds.
- **Solvers:** algorithm steps, step sizes, active sets, iteration state, stopping and calls to certificate evaluators. Separate algorithms by actual shared responsibility rather than constructing a universal solver superclass.
- **Backends:** hardware execution and optional accelerator integration at a measured, reused operation boundary. CPU and CUDA share native torch implementations where appropriate. Keep core imports torch-only (plus the currently allowed standard-library modules). Preserve optional backend packaging and existing hardware scope.
- **Public orchestration:** preserve the top-level API, current module import paths, tensor contracts, defaults and result keys. Domain-specific workflows compose the internal packages. A moved function has one implementation; old paths use thin re-exports when compatibility requires them.

The intended dependency direction is public orchestration → solvers → certificates / criteria / operators → shared tensor and execution primitives. Operators and backends remain independent of higher-level solvers. Extract lower-level pure helpers when the present import graph would create a cycle. In particular, keep local-normalizer optimization above pure certificate evaluation. Existing private imports used by other production modules or tests must be mapped during inventory.

## 3. Current migration anchors

Observed at main `65d812a9592c4cb89d27b394360945f20cbebf66`; refresh before dispatch.

| Existing source | Lines | Initial extraction candidates |
|---|---:|---|
| `approximate.py` | 611 | low-rank updates, projections, D/A/I search, E-optimal, robust certificate evaluation |
| `d_optimal_design.py` | 1579 | exact search, linear scores, block/split/nested/strip-plot internals, public orchestration |
| `information.py` | 473 | exact/weighted information versus diagnostics and power |
| `criteria.py` | 127 | move to compatible criteria package when useful |
| `continuous.py` | 270 | enclosure and certificate helpers versus continuous-design solver |
| `robust.py` | 58 | parameter-box lower bound |
| `exchange.py`, `k2_exchange.py`, `two_swap.py` | 233, 245, 173 | exchange search versus shared low-rank/tiled operations |
| `bayes.py` | 96 | EIG estimators and greedy design; projected gradient solver after #1281 |

The open #1279 and queued #1276/#1277 touch approximate-design logic; #1281 touches Bayesian code. The Architect coordinates their acceptance or rebasing before extracting those regions. Active PRs retain their ownership and verified mathematical gates.

## 4. Execution sequence

Architect: take ownership of this Scientist decision, review and merge its documentation PR through normal CI, add a modularization row to the capability matrix, and dispatch the following bounded migration slices. Begin inventory and planning in the next available Architect cycle. Use W24 consolidation for the first behavior-preserving extraction and continue through normal task dispatch, with feature work running on disjoint files.

| Slice | Deliverable | Ordering |
|---|---|---|
| M0 | Current import/function inventory, migration map, accepted baseline, first scoped Engineer issue | First |
| M1 | Extract projections and shared low-rank operations; preserve legacy aliases used by current code | After relevant approximate PRs |
| M2 | Separate finite/robust certificate evaluation from search and local reference optimization | After M1; use verified P9 gates |
| M3 | Split approximate/E-optimal/robust solver families, using new adaptive/entropic methods at their accepted gates | Coordinate #1276/#1277 |
| M4 | Separate information assembly, continuous enclosures and criteria as useful; preserve imports from `torchoed.criteria` | After dependency inventory |
| M5 | Incrementally extract exact and structured-design internals from `d_optimal_design.py` and exchange modules | Independent slices by design family |
| M6 | Extract shared gradient solver and consolidate concrete backend boundaries; route new features into their owning module | As corresponding P5/P7 evidence lands |

The Architect chooses the smallest useful file-disjoint slice, publishes exclusive file ownership, budget and acceptance criteria on each Engineer issue, and tracks completed slices in #83 and the capability matrix. Engineers carry out migrations under the existing START/CLAIM/HANDOFF process. The Mathematician addresses only mathematical questions arising from the migration. Keep the existing role, CI, exact-SHA review, frozen held-out and publication rules.

## 5. Definition of done for each migration slice

1. Preserve public imports and `__all__`, documented module imports, keyword parameters, defaults, return keys, dtype/device behavior, numerical stopping semantics and differentiation behavior. When converting `criteria.py` into `criteria/`, perform the file-to-package transition atomically with compatible exports, including private names still used internally.
2. Preserve existing numerical algorithms in relocation PRs. Demonstrate equivalence on the same seeded or analytic input against the accepted baseline and independent existing oracles; record any numerical change as a separate explicitly scoped task.
3. Run the applicable existing tests and API snapshot checks, build/install the wheel, run documentation snippets and normal cross-platform final-head CI. Update the existing import-policy smoke test to inspect nested Python packages (its current top-level glob would miss new modules) in the first extraction slice. Preserve current dependency and tensor-only policies.
4. Keep tests, reports, frozen held-out outcomes and mathematical gate history intact. Use existing benchmark evidence for unchanged operations and a small same-host regression check when a moved hot path changes execution. Record performance separately from numerical equivalence.
5. Keep one canonical implementation per extracted function, a readable import direction and a small diff. Introduce packages through real code migration; retain compatibility re-exports only where used. Avoid speculative general-purpose framework layers.

**Exit:** the target responsibilities have working implementations and clear owners; public API compatibility, wheel installation, documentation and CI are verified; actual remaining exceptions are recorded in the matrix. The Architect reports migration progress alongside the scientific deliverables.

## 6. Authority

This is a Scientist-directed internal architecture decision for TorchOED, compatible with the pinned SAE V3.5 Simplicity Contract. The roadmap phases and existing approved research tasks continue. The Architect is explicitly authorized to review and merge this documentation PR and dispatch the implementation slices without another Scientist decision. Changes to numerical algorithms, external API contracts, dependencies or release policy follow their existing approval and verification process.
