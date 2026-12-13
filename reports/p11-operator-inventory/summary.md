# P11 shared-operator inventory

## Environment

Source `main` at `16380ad75b0798b7add96af1175a8ad3cad86710`. The inventory covers the production `src/torchoed` tree at that SHA. Function lengths run from the first definition line through the final body line. Nested functions use qualified names. A function can appear in several families when it contains several distinct operations. Tests, examples and re-exports have no implementation rows.

I scanned function bodies for the six operation families and checked the candidates against their tensor operations. Call sites resolve local names, relative imports and known re-exports. Callable references passed into another function are attributed to the function that passes them. The CSV only lists call sites that can be resolved from source. Public callers outside the package and targets selected dynamically at runtime have no static entry. The `canonical` column identifies a current shared implementation; `duplicate_of` marks a confirmed common core even where an enclosing solver has different validation or state.

## Families

| Family | Implementations | Owner and responsibility |
| --- | ---: | --- |
| Fisher / Gram / Gauss–Newton assembly | 57 | `operators/information.py` (§1, “exact/weighted information, Gram/Fisher operations”) |
| Rank-one / rank-k updates | 20 | `operators/low_rank.py` (§1, “rank-one / rank-k updates, shared exchange identities”) |
| Criteria and spectral evaluations | 75 | `criteria/optimality.py` for “D/A/I/E/c/G/V objectives and sensitivities” and `operators/spectral.py` for “shared factorization and spectral primitives” (§1) |
| Projection and mirror updates | 13 | `operators/projections.py` (§1, “simplex and spectraplex projections”); §2 assigns projections to operators and step policy to solvers |
| Sensitivity and leverage reductions | 61 | `criteria/optimality.py` for criterion-specific derivatives, reusable reductions in operators (§2, “sensitivities shared by multiple methods”) |
| Exchange and top-k selection | 36 | `operators/low_rank.py` for “shared exchange identities”; solver files for orchestration and operators for “tiled reductions” (§1–2) |

### Fisher / Gram / Gauss–Newton assembly

The common weighted Gram appears in certificates, screening, approximate design, PDHG, regret and sampling. The shared public operator validates functionality and shapes; inline forms can cache Cholesky factors, accept a signed extrapolated iterate, or work only on active rows. The exact selected-row Gram is repeated in the exact and exchange solvers, with different failure and rank checks. OE input design duplicates the real-plus-imaginary Gram between D, L/c and refinement. The grid paths cache the two feature matrices; refinement rebuilds them at each new support. MNL/MaxDiff, population Fisher blocks and structured designs have distinct centering or covariance terms.

### Rank-one / rank-k updates

The common inverse rank-one outer-product algebra is shared by the D and A/I helpers in `operators/low_rank.py`, and appears inline in subset selection, ridge DPP and sensor A placement. The sign, denominator and maintained auxiliary state differ. The rank-two/rank-four scores in exchange and the low-dimensional Woodbury sensor replacement operate on different update shapes. Structured scores assemble their covariance corrections per layout. The CSV distinguishes those specialized uses from interchangeable implementations.

### Criteria and spectral evaluations

The KL and Wasserstein scenario kernels repeat the same batched normalized log-determinant and leverage computations. Several solvers independently sum log Cholesky diagonals after factorization. A/I traces differ in sign convention, predicted moment and reuse of whitened rows or inverse factors. PDHG's dual spectral map and E/spectraplex eigenproblems use eigenpairs for different objectives. The sensor Lanczos quadrature and its randomized probe estimator are separate from exact logdet evaluation.

### Projection and mirror updates

The PDHG simplex projection and the shared simplex projection implement the same sorted-prefix threshold. PDHG takes a maximum over prefix candidates on-device; the shared operator indexes the final feasible prefix with a host scalar. Wasserstein and regret already share the floor-clipped KL update. The Euclidean floor projection is a separate affine transformation of the simplex projection. KL-ball, transport-row softmax, Burg and spectraplex updates have different feasible sets or mirror geometry.

### Sensitivity and leverage reductions

D leverage is computed as a squared whitened-row norm in criteria and multiple solvers. Some callers keep the triangular factor, others compute it from their own information matrix. The normalized scenario D implementation is identical across KL and Wasserstein. A and I need an extra solve or a moment transform. Full-candidate maxima, active-set maxima and scenario averages are separate reductions with distinct certificate meanings.

### Exchange and top-k selection

The exchange solvers share determinant-ratio algebra for small replacement moves, with separate rank-four paths and tiled or pruned searches. Linear A/I, structured-plot and sensor exchanges use distinct scores. Top-k reductions appear in both certificates and selection, but candidate masks, tie conventions, bounds and tile iteration differ. The rows distinguish those conventions where they affect reuse.

## Candidate extraction slices

Estimated net lines are removals, ordered by largest estimated reduction first.

| Family | Functions to unify | Owner module | Files touched | Est. net lines |
| --- | --- | --- | --- | ---: |
| Criteria and sensitivity | KL and Wasserstein `_scenario_stats` | `criteria/optimality.py` | `criteria/optimality.py`, `solvers/kl_robust.py`, `solvers/wasserstein.py` | −6 |
| Projection | `_project_simplex` and `_simplex_projection` | `operators/projections.py` | `operators/projections.py`, `solvers/pdhg.py` | −5 |
| Assembly | Shared raw weighted Gram in `screen_d`, `screen_maximin`, `screen_kiefer` and `screen_e` | `operators/information.py` | `operators/information.py`, `certificates/screening.py` | −2 |
