# API reference

All 56 names are exported from `torchoed`; tensor shapes, numerical guards and resource limits are detailed in the linked [source contracts](https://github.com/JohnnyZPiggy/TorchOED/tree/6c9d63d3b48b5afe6a3189364e19614d9897854d/docs). Search accepts unbatched CPU float64 features; constructors expose their explicit device/dtype choices. Signatures below preserve the source parameters, defaults and annotations.

## Candidate construction

`minimum_aberration(k: int, runs: int, *, blocks: int = 1, dtype: torch.dtype = torch.float64, device: torch.device | str | None = None) -> dict`

Return the first lexicographically minimum word-length pattern among regular fractions, optionally restricted to blocks unconfounded with main effects and two-factor interactions (§108–§109). Covered runs: 8/16/32/64, k up to 7/15/14/12; blocked k ≤ 11, blocks 2/4/8 (8 only for runs ≤ 32). Returns design, generators, wlp, block, block_generators and block_confounded (zero-based effect tuples up to order 3); infeasible or uncovered sizes raise ValueError.

`full_factorial(levels: list[int] | tuple[int, ...], *, device: torch.device | str | None = None, max_elements: int = 1_000_000) -> torch.Tensor`

Return integer level-index rows, with the last factor varying fastest.

`ff2n(k: int, *, device: torch.device | str | None = None, dtype: torch.dtype = torch.float64, max_elements: int = 1_000_000) -> torch.Tensor`

Return the signed corners of a k-factor two-level factorial.

`fractional_factorial(m: int, generators: list[list[int] | tuple[int, ...]] | tuple[list[int] | tuple[int, ...], ...], *, dtype: torch.dtype = torch.float64, device: torch.device | str | None = None, max_elements: int = 1_000_000) -> torch.Tensor`

Return `ff2n(m)` with one unsigned product column per generator. Each generator lists distinct zero-based base columns.

`fractional_factorial_generators(k: int, runs: int) -> list[list[int]]`

Return fresh lists of zero-based generator columns from the first FrF2 catalogue entry for the requested size. Supports k = 4–7 with 8 runs, 5–11 with 16 runs, 6–11 with 32 runs, and 7–11 with 64 runs. Other pairs raise `ValueError`. Use `ff2n` for a full factorial.

`fold_over(X: torch.Tensor, factor: int | None = None) -> torch.Tensor`

Append a copy with every factor negated, or with only the selected zero-based factor negated. Preserve dtype and device.

`word_length_pattern(X: torch.Tensor, *, max_elements: int = 1_000_000) -> torch.Tensor`

Return the generalized word-length pattern in float64 on the input device. The input has one or more rows and only −1 and +1 entries. Resolution is the first nonzero word length, or infinity when every entry is zero. The product table uses `X.shape[0] * 2**X.shape[1]` elements.

`definitive_screening(k: int, *, dtype: torch.dtype = torch.float64, device: torch.device | str | None = None) -> torch.Tensor`

Return the (2c + 1)-run three-level definitive screening design `[C_k; −C_k; 0]` from a Paley or doubled-Paley conference matrix of order c. Supports k = 3–20 and 23–30. No order-22 conference matrix exists for k = 21 or 22.

`plackett_burman(runs: int, *, dtype: torch.dtype = torch.float64, device: torch.device | str | None = None) -> torch.Tensor`

Return a balanced, orthogonal two-level design of shape (runs, runs − 1) with entries ±1. Supports multiples of four from 4 to 48.

`central_composite(k: int, *, alpha: str | int | float = "orthogonal", center: tuple[int, int] = (4, 4), dtype: torch.dtype = torch.float64, device: torch.device | str | None = None, max_elements: int = 1_000_000) -> torch.Tensor`

Return the coded cube followed by axial rows, with the specified center counts in each block. Choose `alpha="orthogonal"`, `"rotatable"`, `"faces"` or a positive finite number.

`box_behnken(k: int, *, center: int = 3, dtype: torch.dtype = torch.float64, device: torch.device | str | None = None) -> torch.Tensor`

Return coded Box–Behnken rows followed by center rows for 3 to 7 factors. Uses two-factor pairs for 3 to 5 factors and three-factor blocks for 6 or 7.

`simplex_centroid(q: int, *, dtype=torch.float64, device=None) -> Tensor`

One point per nonempty component subset, by subset size then lexicographic support; `q >= 2`.

`mixture_vertices(lower, upper, *, constraints=(), face_dims=(), dtype=torch.float64, device=None) -> Tensor`

Linearly constrained simplex vertices in exact lexicographic order, then vertex-mean centroids for each requested face dimension (1 through q−1). Bounds and constraint values are int, float, Fraction or str; floats use their shortest decimal. Each `constraints` item is `(a, lo, hi)`, imposing `lo <= a @ x <= hi`; `a` has q entries and either side may be `None`, but not both. Equalities and lower-dimensional regions are allowed; dimensions above the region's add no rows. Invalid inputs or empty regions raise `ValueError`. Exact enumeration is intended for textbook sizes (q ≤ 8, K ≤ 4); see gate §126–§127 and the [mixture guide](industrial.md#mixture-designs).

`simplex_lattice(q: int, m: int, *, dtype: torch.dtype = torch.float64, device: torch.device | str | None = None, max_elements: int = 1_000_000) -> torch.Tensor`

`lhs(n_samples: int, n_factors: int, *, generator: torch.Generator | None = None, device: torch.device | str | None = None, dtype: torch.dtype = torch.float64, mode: str = "random", restarts: int = 10, max_iter: int | None = None, max_elements: int = 1_000_000) -> torch.Tensor`

Draw a random jittered Latin hypercube (default), or use `mode="maximin"` (Morris–Mitchell φ₁₅), `mode="maxpro"` (Joseph–Gul–Ba ψ), or `mode="uniform"` (centred L2 discrepancy CD2) for midpoint designs. Optimised modes evaluate every within-column swap in batches and take the best improving swap. `restarts=10` chooses the best of independent random starts; `max_iter=None` runs each to convergence. The supplied generator controls all starts; dtype and device are retained. These modes use the box only, with no fixed runs or dual certificate.

`space_filling_diagnostics(X: torch.Tensor, *, p: float = 15) -> dict[str, torch.Tensor]`

For a floating 2-D design with n ≥ 2 rows in [0, 1]^k, returns `min_distance`, Morris–Mitchell `phi_p`, Joseph–Gul–Ba `maxpro` and centred L2 discrepancy `cd2` as scalar tensors in the input dtype and device. Shared coordinates give infinite MaxPro. Dense cost is O(n² k); see P2 gate §86–87.

`fast_flexible_filling(n: int, k: int, *, A=None, b=None, disallowed=(), n_candidates=2**14, seed=0, max_iter=100, dtype=torch.float64, device=None) -> torch.Tensor`

Select n feasible scrambled-Sobol candidates on [0, 1]^k using batched Lloyd k-means and cluster-wise MaxPro exchange. Linear constraints `A x ≤ b` and `disallowed` use `feasible_candidates`. Candidate count must be a power of two. Raises `ValueError` for too few feasible candidates or an empty final cluster. Returns points in cluster order on the requested dtype/device; each loop stops on convergence or `max_iter`. No fixed runs, dual bound or GPU timing claim; see P2 gate §89–91.

`sobol(n: int, d: int, *, scramble: bool = False, seed: int | None = None, skip: int = 0, balance: str = "exact", dtype: torch.dtype = torch.float64, device: torch.device | str | None = None, max_elements: int = 1_000_000) -> torch.Tensor`

Draw exactly n points using native CPU Sobol generation followed by the requested device transfer.

## Features and constraints

`scheffe_features(X: torch.Tensor, model: str = "quadratic", *, max_elements: int = 1_000_000) -> torch.Tensor`

Return linear, quadratic or special-cubic Scheffé columns: components, then pair products, then triple products, each lexicographically ordered. No intercept or squares. Preserves dtype, device and autograd; accepts finite floating 2-D tensors with at least two columns. Rows need not sum to one. See [mixture guide](industrial.md#mixture-designs).

`mixture_process_features(S, P, *, max_elements=1_000_000) -> Tensor`

Kronecker crossing of nonempty floating 2-D features with matching dtype/device; process row varies fastest. Preserves dtype, device and autograd; checks the output element budget. See [mixture guide](industrial.md#mixture-designs).

`polynomial_features(C: torch.Tensor, degree: int = 2, include_bias: bool = True, *, max_elements: int = 1_000_000) -> torch.Tensor`

Build bias, linear, square and pair-product columns for degree one or two while preserving autograd.

`effects_coding(codes: torch.Tensor, levels: int) -> torch.Tensor`

Encode int64 categorical codes with unit vectors and an all-minus-one final level.

`feasible_candidates(C: torch.Tensor, *, A: torch.Tensor | None = None, b: torch.Tensor | None = None, disallowed: list[dict[int, float]] | tuple[dict[int, float], ...] = ()) -> torch.Tensor`

Return a boolean mask for linear inequalities and excluded matching level combinations.

`jacobian_features(model: torch.nn.Module, X: torch.Tensor, *, params: list[str] | tuple[str, ...] | None = None, max_elements: int = 1_000_000) -> torch.Tensor`

Build detached scalar-response Jacobian rows at the module's current parameters.
Call `model.eval()` first. `params=None` selects all trainable parameters in
`named_parameters()` order; explicit names select and order flattened columns.
The module is unchanged; output has the model dtype and shape `(m,q)`, checked
against `max_elements` before differentiation. Certificates apply only to the
linearized problem at these parameters over the supplied candidates.

For Michaelis–Menten with nominal `(V,K)=(1,1)`, the local two-point D design
on this grid is `{0.5,2}`:

```python
import torch
from torchoed import jacobian_features, optimal_design, next_batch

class MichaelisMenten(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))

    def forward(self, x):
        V, K = self.theta
        return V * x / (K + x)

model = MichaelisMenten().eval()
x = torch.linspace(0.01, 2, 200, dtype=torch.float64)
F = jacobian_features(model, x)
result = optimal_design(F, 2, criterion="D", generator=torch.Generator().manual_seed(0))
assert result["ids"].tolist() == [49, 199]
new_ids = next_batch(F, result["ids"], 1, generator=torch.Generator().manual_seed(0))
```

`next_batch(F: torch.Tensor, run_ids: list[int] | tuple[int, ...] | torch.Tensor, k: int, *, criterion: str = "D", restarts: int = 10, generator: torch.Generator | None = None, **kwargs: int) -> torch.Tensor` returns sorted new int64 IDs, forwarding kwargs to `optimal_design`.
Certificates describe the full augmented design conditional on `run_ids`, for the current linearization only.

`information_batch(K: torch.Tensor, noise_variance: float, k: int, *, restarts: int = 10, generator: torch.Generator | None = None) -> dict[str, object]`
Takes a latent (noise-free) GP posterior covariance and returns sorted distinct candidate `ids` and their recomputed information `gain` (§169).
The ridge D-exchange search is heuristic; GP fitting and Ax trial handling stay outside TorchOED.

## Information

`exact_information(F: torch.Tensor, ids: torch.Tensor, *, normalized: bool = False, allow_repeats: bool = False, max_elements: int = 1_000_000) -> torch.Tensor`

Form the chosen rows' Gram matrix, optionally normalized by the number of observation events.

`weighted_information(F: torch.Tensor, w: torch.Tensor, *, max_elements: int = 1_000_000) -> torch.Tensor`

Form information from nonnegative candidate weights summing to one.

`design_diagnostics(F: torch.Tensor, ids: torch.Tensor, *, region: torch.Tensor | None = None, effect: float | torch.Tensor | None = None, alpha: float = 0.05, blocks: list[int] | tuple[int, ...] | None = None, whole_plots: list[int] | tuple[int, ...] | None = None, eta: float = 1.0, subplots: list[int] | tuple[int, ...] | None = None, eta_sub: float = 1.0, strip: tuple[int, int] | None = None, eta_row: float = 1.0, eta_col: float = 1.0, covariates: torch.Tensor | None = None, alias: torch.Tensor | None = None, groups: list[list[int]] | None = None, centered: bool = True) -> dict[str, torch.Tensor | list[int]]` returns design-column correlations and VIFs, scaled prediction variances, and their sorted values for the fraction-of-design-space curve.

Pass `blocks` and `whole_plots` together when every block boundary is a plot boundary for `M_C` correlation/VIF, centered SPV/FDS and t/F power with approximate containment df `w - g - h` (whole plot) and `n - w - (p - h)` (subplot), requiring positive residual df for power (§74–§75).
With `centered=False` (bool, unstructured only), all columns use uncentred Gram correlations and VIFs; SPV/FDS, power and alias outputs are unchanged. The default `True` retains centred diagnostics, undefined on Scheffé designs.

With `effect`, `groups=[[j, ...], ...]` adds effect-group F-test `group_power` in the given order (§56–§57). Groups must be a non-empty list of non-empty lists of distinct Python coefficient indices; overlaps are allowed. Structured designs also return int64 `group_df`; whole-plot groups must lie in one stratum. The existing `power` and `df` are unchanged. Whole-plot F power is exact in §19.5 and otherwise uses approximate containment degrees of freedom. Groups require `effect`.

Pass omitted-term columns as `alias=G` to get `(F₁ᵀF₁)⁻¹F₁ᵀF₂` under the result key `"alias"`, with `F₁ = F[ids]` and `F₂ = G[ids]`. `G` must be two-dimensional and match the row count, dtype and device of `F`. The alias calculation requires an unstructured design with a full-rank fitted model.

Pass fixed per-run `covariates=Z` (finite `(len(ids), c)` tensor, `c >= 1`, matching F dtype/device; `[1 Z]` full rank) for covariate-adjusted correlation/VIF, centered SPV/FDS and t/F power (§68–§69). The information is `M_Z = F[ids].T @ Q @ F[ids]`, eliminating `[1 Z]`; residual df is `n - 1 - c - p` and must be positive for power. Cannot combine with blocks, whole plots or alias. F has no intercept; singular information raises in Cholesky.

Pass `strip=(r, c)` with positive `eta_row`, `eta_col` for crossed GLS diagnostics and row/column/cell containment power (exact in the balanced orthogonal case with an intercept, otherwise approximate; §117–§118); whole plots, subplots, blocks, covariates and alias are excluded.

Pass nested `subplots` with `whole_plots` and positive `eta_sub` for GLS diagnostics and three-stratum containment power (§114–§115); blocks, covariates and alias are excluded.

## Criterion scores

`d_optimality(M: torch.Tensor, *, max_elements: int = 1_000_000) -> torch.Tensor`

Return logdet M for numerically positive-definite information matrices.

`a_optimality(M: torch.Tensor, *, max_elements: int = 1_000_000) -> torch.Tensor`

Return −trace(M⁻¹) through Cholesky solves.

`e_optimality(M: torch.Tensor, *, max_elements: int = 1_000_000) -> torch.Tensor`

Return the minimum eigenvalue for numerically positive-semidefinite information matrices.

`c_optimality(M: torch.Tensor, c: torch.Tensor, *, max_elements: int = 1_000_000) -> torch.Tensor`

Return −cᵀM⁻¹c for a matched contrast vector and positive-definite information matrix.

`g_optimality(M: torch.Tensor, F: torch.Tensor, *, max_elements: int = 1_000_000) -> torch.Tensor`

`v_optimality(M: torch.Tensor, F: torch.Tensor, *, max_elements: int = 1_000_000) -> torch.Tensor`

`i_optimality(M: torch.Tensor, W: torch.Tensor, *, max_elements: int = 1_000_000) -> torch.Tensor`

G and V return negative maximum and mean prediction variance; I returns `-tr(M^-1 W)`.
Inputs match batches exactly: SPD `M`, candidate rows `F`, symmetric PSD moment `W`.

## Approximate designs

`approximate_design(F: torch.Tensor, criterion: str = "D", *, B: torch.Tensor | None = None, tol: float = 1e-9, max_iter: int = 100_000, initial_weights: torch.Tensor | None = None, prior_batch_size: int = 32, method: str = "pairwise", screen_every: int = 0, gram: str = "float64") -> dict[str, torch.Tensor | float | int]`

For multiplicative D, gram='float32' uses §246 float32 search with a float64 finish and certificate.

`initial_weights` reuses a previous approximate design as the starting point for a related solve. Supply a finite nonnegative float64 tensor of shape `(m,)` on the same device as `F`, with weights summing to one within `1e-12`. Candidate rows must retain the meaning and order of the supplied weights. The solver preserves the caller's tensor and returns a fresh criterion value and efficiency certificate for the current `F`. An omitted starting point uses the existing initialization. A singular starting information matrix raises through the existing Cholesky factorization. See #777 for the recorded cold/warm example.

Returns `weights`, `value`, `efficiency_bound` and `iterations` for approximate D/A/I designs in CPU or CUDA float64, with the device following `F`. The bound β certifies efficiency relative to the approximate optimum; see `docs/P3_GATE.md` §149–§153. With `method="multiplicative"` (2D `F` only), uses `docs/P5_GATE.md` §174 monotone multiplicative updates (uniform start unless `initial_weights` is given; zeros stay zero; no iteration bound is proved).

`e_optimal_design(F: torch.Tensor, *, tol: float = 1e-4, max_iter: int = 100_000) -> dict[str, torch.Tensor | float | int]`

Returns `weights`, `value`, `upper`, `efficiency_bound`, `E` and `iterations` for E-optimal approximate designs in CPU or CUDA float64 by `docs/P5_GATE.md` §177 Euclidean extragradient. `value <= V <= upper` and `efficiency_bound = value / upper` lower-bounds E-efficiency when `V > 0`; ergodic rate `upper - value <= 2 L_bd / T` with no last-iterate guarantee; float64 bounds, not interval certificates.

`kiefer_certificate(F: torch.Tensor, weights: torch.Tensor, q: float, *, E: torch.Tensor | None = None) -> dict[str, torch.Tensor | float]`

Returns `value`, `S`, `sensitivities`, `efficiency_bound`, `dual` and `upper` for Kiefer Φ_q optimality (`q <= 0`; `q = 0` D, `q = -1` A) by `docs/P5_GATE.md` §184; `value <= V <= upper` and `efficiency_bound <= value / V` for finite candidates.

`kiefer_design(F: torch.Tensor, q: float, *, rho: float | None = None, tol: float = 1e-6, max_iter: int = 100_000, initial_weights: torch.Tensor | None = None, method: str = "multiplicative") -> dict[str, torch.Tensor | float | int | str]`

Monotone multiplicative Kiefer Φ_q optimizer for every `q < 0` (`docs/P5_GATE.md` §188, §191) with default exponent `rho = 1 / (1 - q)`, or away-step Frank–Wolfe (`method="away"`, `docs/P5_GATE.md` §200; ignores `rho`, exact rank-one line search with away/drop steps, linear rate in information-matrix space per §200 (b) with no iteration-count guarantee). Returns `weights`, `value`, `efficiency_bound`, `iterations` and `reason` using the §184 certificate `efficiency_bound = S / max_i d_i <= eff(w)`; no iteration-rate claim is made for `method="multiplicative"`.

`screen_d(F: torch.Tensor, weights: torch.Tensor) -> torch.Tensor`

Returns a bool mask of candidates certified zero in every D-optimal design by `docs/P5_GATE.md` §189 (a), using the Harman–Pronzato threshold on normalized sensitivities with the `(1 - 1e-9)` relative margin of §189 (f).

`screen_maximin(F: torch.Tensor, weights: torch.Tensor, *, c: torch.Tensor | None = None) -> torch.Tensor`

Returns a bool mask of candidates certified zero in every finite-scenario maximin D-optimal design by `docs/P5_GATE.md` §189 (b), using per-scenario thresholds with the `(1 - 1e-9)` relative margin of §189 (f).

`screen_kiefer(F: torch.Tensor, weights: torch.Tensor, q: float) -> torch.Tensor`

Returns a bool mask of candidates certified zero in every Kiefer Φ_q-optimal design (`q < 0`) by `docs/P5_GATE.md` §190 (a), with the `(1 - 1e-9)` relative margin.

`screen_e(F: torch.Tensor, weights: torch.Tensor, E: torch.Tensor) -> torch.Tensor`

Returns a bool mask of candidates certified zero in every E-optimal design by `docs/P5_GATE.md` §190 (b) (G = 0 rule for a finite symmetric PSD trace-1 dual matrix `E`), with the `(1 - 1e-9)` relative margin.

`efficient_rounding(w: torch.Tensor, n: int) -> dict[str, torch.Tensor | float]`

Returns int64 `counts`, ascending repeated candidate `ids` and the rounding efficiency bound `epsilon` by `docs/P3_GATE.md` §151, for float64 weights and `n` at least the support size. Multiplying `epsilon` by the approximate design certificate bounds efficiency relative to the approximate optimum and the best exact design.

`maximin_certificate(F: torch.Tensor, weights: torch.Tensor, criterion: str = "D", *, B: torch.Tensor | None = None, lam: torch.Tensor | None = None, tol: float = 1e-9, max_iter: int = 100_000) -> dict[str, torch.Tensor | float]`

Returns `worst_efficiency_lower`, `ratio_bound`, `scenario_values`, `local_values`, `local_bounds` and `lam`. By §161–§162, `ratio_bound` lower-bounds the ratio to the standardized maximin optimum over the supplied finite scenarios only. No shared maximin optimizer is run; local `approximate_design` solves supply the normalizer enclosures.

`maximin_design(F: torch.Tensor, criterion: str = "D", *, B: torch.Tensor | None = None, tol: float = 1e-6, max_iter: int = 10_000, initial_weights: torch.Tensor | None = None, local_tol: float = 1e-9, local_max_iter: int = 100_000, method: str = "frank_wolfe", delta: float = 0.5) -> dict[str, torch.Tensor | float | int | str]`

Returns fresh `weights`, `worst_efficiency_lower`, `ratio_bound`, `iterations`, `temperature` and `reason` using §163 smoothed Frank–Wolfe with enclosed local normalizers. Certification concerns the supplied finite scenarios only; `max_iter`, `temperature` and `line_search` stops do not claim convergence, a rate or true-prior robustness. `method="mirror_prox"` is the `docs/P9_GATE.md` §180–§181 restricted adaptive entropic mirror-prox for D (weights ≥ δ/m on every candidate; suits small interior problems). `method="interior"` runs a primal-dual interior-point search for D, A, or I (for `m > 2 000` it uses an active set and evaluates the certificate on all `m` candidates). The returned certificate is always the §161–§162 enclosure at the returned design.

`box_lower_bound(F0: torch.Tensor, J0: torch.Tensor, H: torch.Tensor, weights: torch.Tensor, half_widths: torch.Tensor, *, q: torch.Tensor | None = None, b0: float | None = None) -> dict[str, float]`

Returns `lower`, `relative`, `absolute`, `epsilon`, `kappa` and `b0` as Python floats, lower-bounding `inf_box (log det M(w, θ) − c(θ))/p` over a parameter box (§175–§176). Float64 bounds, not interval certificates; `H` is the caller's Hessian operator-norm bound on the box.

`box_hessian_bounds(model: str, x: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor`

Returns closed-form Hessian operator-norm bounds `H_i` over a parameter box `[lower, upper]` for `"michaelis_menten"`, `"emax"`, `"exp_decay"`, or `"logistic"` by `docs/P9_GATE.md` §185; float64 bounds, not interval certificates.

`box_affine_bound(F0: torch.Tensor, J0: torch.Tensor, H: torch.Tensor, weights: torch.Tensor, half_widths: torch.Tensor, *, M0: torch.Tensor | None = None) -> dict[str, float]`

Piecewise-affine second-order box lower bound on `inf_B l(w, θ)` over a parameter box (`docs/P9_GATE.md` §197), returning `lower`, `mu`, `K1`, `K2`, `affine`, `C` and `logdet_M0` as Python floats. Valid for any symmetric positive definite `M0` (defaulting to the centre D-optimal information matrix); float64 bounds, not interval certificates.

`d_optimal_layer(F: torch.Tensor, *, tol: float = 1e-12, max_iter: int = 100_000) -> dict[str, torch.Tensor | bool | float]`

Returns D-optimal `weights`, `information`, a Boolean `support` mask, `certified`, `gap` and `margin` (§248). The support certificate is evaluated in float64 up to rounding. Gradients of weights and information are available only when `certified` is true.

`linear_optimal_layer(F, W=None, *, tol=1e-12, max_iter=100_000)` returns certified A-optimal weights and information (I-optimal with W) with an implicit adjoint gradient (§252).
`linear_newton_finish(F, W=None, *, tol=1e-12, max_iter=100_000, newton_steps=30)` refines a certified A/I-optimal design by restricted Newton on its support with a full-set efficiency certificate (§252).

`evsi(prior, likelihood, utility, *, cost=0.0, repeats=1)` computes exact finite-state/action gross and net EVSI, EVPI, Bayes expected regret, posterior value, baseline and best experiment, supporting i.i.d. repetitions (§254).

`gaussian_evsi(design, prior_mean, prior_cov, noise_std, alpha, beta, *, cost=0.0, tau=None, samples=0, generator=None)` computes exact `J = 2` Gaussian-linear EVSI, smooth reparameterised EVSI (`tau > 0`), and plain Monte Carlo EVSI (`J > 2`) with autograd design gradients and bias bound `tau log J` (§256).

`entropic_d_layer(F, tau, *, tol=1e-12, max_iter=200)` gives entropy-regularized D-optimal weights and information, an implicit adjoint gradient, and D-efficiency ≥ exp(−τ log m / p) (§249).

`entropic_linear_layer(F, tau, W=None, *, tol=1e-12, max_iter=200)` gives entropy-regularized A-optimal (I-optimal with W) weights and information, an implicit Woodbury adjoint gradient, and A/I-efficiency ≥ max(0, 1 − τ log m / φ) (§255).

`box_maximin_design(features, hessian_bounds, lower: torch.Tensor, upper: torch.Tensor, *, criterion: str = "D", eps: float = 0.1, tol: float = 1e-6, max_boxes: int = 4096, max_rounds: int = 50, whiten: bool = False, metric_hessian_bounds=None, master: str = "frank_wolfe") -> dict[str, torch.Tensor | float | int | str]`

Branch-and-bound maximin D- or A-optimal design over a parameter box (`docs/P9_GATE.md` §195 (b), §197 (d), §215), certifying `tau* in [lower, upper]` in standardized log-efficiency units (`(log det M - phi) / p` for D, `log(Phi* / Phi)` for A). `master="interior"` supports D and A and caches local box optima (solved via K = 1 interior search for D). Returns `weights`, `lower`, `upper`, `boxes`, `rounds` and `reason`; float64 bounds, not interval certificates, with worst-case `O(eps^-d)` boxes (§197 (e)).

`mm_efficiency_certificate(x: torch.Tensor, w: torch.Tensor, lo: float, hi: float, *, tol: float = 1e-6, coordinate: str = "log") -> dict[str, float | int]`

Minimum Michaelis–Menten D-efficiency on a positive parameter interval (`docs/P9_GATE.md` §234). Returns `lower`, `upper`, `argmin` and `leaves` using float64 bounds up to rounding.

`expdecay_efficiency_certificate(x: torch.Tensor, w: torch.Tensor, lo: float, hi: float, *, tol: float = 1e-6, coordinate: str = "b") -> dict[str, float | int]`

Minimum exponential-decay D-efficiency on a positive parameter interval (`docs/P9_GATE.md` §236). Returns `lower`, `upper`, `argmin` and `leaves` using float64 bounds up to rounding.

`kl_robust_design(F: torch.Tensor, prior: torch.Tensor, rho: float, *, c: torch.Tensor | None = None, delta: float = 1e-3, steps: int = 2000, method: str = "supergradient", tol: float = 1e-6) -> dict[str, torch.Tensor | float | int]`

KL-ambiguity distributionally robust D-efficiency optimizer over finite scenarios using projected supergradient (`docs/P9_GATE.md` §186) or entropic mirror-prox (`docs/P9_GATE.md` §194). Returns `weights`, `prior`, `value`, `upper` and `iterations` with `value <= tau_rho* <= upper` for the supplied finite scenarios; float64 bounds, not interval certificates.

`sensor_placement(K: torch.Tensor, k: int, *, sigma: float = 1.0, tol: float = 1e-8, max_iter: int = 10_000) -> dict[str, torch.Tensor | float | int | str]`

Relaxed D-optimal sensor placement maximizing `Ψ(w) = log det(I_m + σ⁻² D_w^{1/2} K D_w^{1/2}) = 2 · EIG` (nats) over `{w ∈ [0, 1]^m : ∑ w_i = k}` via pairwise mass-transfer steps with the Frank–Wolfe gap certificate (`docs/P8_GATE.md` §198). Returns `weights`, `value`, `gap`, `iterations` and `reason` with `Ψ* <= value + gap` for the small-side form; float64/float32 bounds, not interval certificates.

`sensor_logdet_bounds(U: torch.Tensor, weights: torch.Tensor, *, sigma: float = 1.0, probes: int | None = 4000, lanczos_steps: int = 10, quad_tol: float | None = None, eta: float = 0.1, generator: torch.Generator | None = None, delta: float = 0.05, gaussian: bool = False, reorth: bool = False) -> dict[str, float | int]`

Matrix-free Lanczos quadrature and stochastic trace bounds on `Ψ = log det(I + H)` (`docs/P8_GATE.md` §198 (b), (c); `probes=None` selects the certified Bernstein probe count per §228, with Rademacher or `gaussian=True` probes). Setting `quad_tol` enables per-probe adaptive Radau stopping once the Radau bracket width is at most `quad_tol * ||z||²` (§337 (a)) and reports `lanczos_matvecs`; `reorth=True` (requires finite `quad_tol`) adds two-pass Gram–Schmidt reorthogonalisation intersected with the overlap-aware §356(b) bracket (float64, conditional; O(j·n·B) memory) and reports `radau_excluded`. Returns `lower`, `upper`, `quad_lower`, `quad_upper`, `delta`, `probes`, `lanczos_matvecs` and `radau_excluded`; the bracket `[lower, upper]` holds with probability `>= 1 - delta` (`delta >= 1` means no guarantee), and per-probe rules are exact-arithmetic float64 bounds, not interval certificates.

`sensor_gap_bound(U: torch.Tensor, weights: torch.Tensor, k: int, *, sigma: float = 1.0, cg_tol: float = 1e-8, cg_max_iter: int = 1000, precond_rank: int = 0, generator: torch.Generator | None = None, screen: bool = False) -> dict[str, torch.Tensor | float | int]`

Matrix-free batched-CG deterministic Frank–Wolfe gap certificate for sensor placement (`docs/P8_GATE.md` §198 (d)). Returns `gap` satisfying `Ψ* - Ψ(w) <= gap` deterministically (float64 bounds, not interval certificates), together with per-sensor gradient intervals `grad_lower`, `grad_upper` and CG iteration count `cg_iterations`. Setting `screen=True` adds `fixed_zero` and `fixed_one` via §341(b) / §351 (float64 comparisons without outward rounding are conditional).

`sensor_swap_bounds(U: torch.Tensor, weights: torch.Tensor, remove: torch.Tensor, add: torch.Tensor, *, sigma: float = 1.0, cg_tol: float = 1e-8, cg_max_iter: int = 1000) -> dict[str, float | int]`

Matrix-free batched-CG positive-split capacitance bracket for the swap log-determinant difference `Ψ(w′) - Ψ(w)` (`docs/P8_GATE.md` §338; float64 bounds, not interval certificates). Returns `lower`, `upper`, `cg_iterations`, `matvecs` and `max_residual`.

`sensor_swap_bounds_batch(U: torch.Tensor, weights: torch.Tensor, remove: torch.Tensor, add: torch.Tensor, *, sigma: float = 1.0, cg_tol: float = 1e-8, cg_max_iter: int = 1000, precond_rank: int = 0, generator: torch.Generator | None = None) -> dict[str, torch.Tensor | float | int]`

Shared-base Woodbury brackets for a batch of swaps from one block (P)CG solve (`docs/P8_GATE.md` §348; optional Nyström PCG via `precond_rank`; float64 bounds, not interval certificates). Returns `lower`, `upper`, `certified`, `cg_iterations`, `matvecs`, `columns` and `max_residual`.

`sensor_swap_search(U: torch.Tensor, weights: torch.Tensor, propose: Callable[[torch.Tensor, int], tuple[torch.Tensor, torch.Tensor]], *, max_steps: int, sigma: float = 1.0, cg_tol: float = 1e-8, cg_max_iter: int = 1000, precond_rank: int = 0, generator: torch.Generator | None = None) -> dict[str, torch.Tensor | list[tuple[torch.Tensor, torch.Tensor]] | float | int | str]`

Fixed-cardinality certified batch swap local search on `sensor_swap_bounds_batch` (`docs/P8_GATE.md` §348; float64 bounds, not interval certificates; use `cg_tol <= 1e-8` for search). Returns `weights`, `accepted`, `lower_gains`, `gain_lower`, `steps`, `stop_reason`, `matvecs` and `certified_frac`.

`sensor_round(K: torch.Tensor, k: int, *, sigma: float = 1.0, weights: torch.Tensor | None = None, upper: float | None = None, max_swaps: int = 1000) -> dict[str, torch.Tensor | float | int | str]`

Rounds relaxed D-optimal sensor weights to a `k`-sensor subset via greedy and optional top-k initialization followed by 1-swap local search (`docs/P8_GATE.md` §205). Greedy achieves at least `(1 - 1/e)` of the integer optimum `Ψ_int*`, and when `upper >= max_{W_k} Ψ` is supplied, `loss = upper - value` upper-bounds `Ψ_int* - Ψ(S)` (float64 bounds, not interval certificates). Returns `subset`, `value`, `greedy_value`, `topk_value`, `start`, `swaps`, `loss` and `reason`.

`sampling_time_design(sensitivity, t_max: float, *, n_grid: int = 1001, derivative_bounds: tuple[float, float, float], delta: float = 0.0, tol: float = 1e-10) -> dict[str, torch.Tensor | float | int]`

D-optimal ODE sampling-time design on `[0, t_max]` with a continuous-time efficiency bound (`docs/P8_GATE.md` §203 (a)–(b)). Solves the discrete D-optimal approximate design on a uniform `n_grid`-point grid and certifies the continuous-time efficiency using the caller-supplied sensitivity derivative bounds `(S0, S1, S2)` and approximation error `delta` (float64 bounds, not interval certificates). Returns `weights`, `times`, `value`, `grid_efficiency_bound`, `continuum_efficiency_bound` and `iterations`.

`maximin_rounding(F, weights, n, criterion="D", *, B=None, lam=None, tol=1e-9, max_iter=100_000)`

Returns `counts`, repeated candidate `ids`, `epsilon`, sharper factor `r`, `ratio_bound_weights`, `ratio_bound_direct`, combined `ratio_bound` and `worst_efficiency_lower`. Section 165 combines direct and transferred certificates using shared local normalizers. Finite scenarios only; relative to the approximate and the best n-run optimum; float64, not interval certificates. Requires `n` at least the positive support size; I requires matched `B(K,p,p)`.

## Exchange and restarted design

`glm_power(X, beta, family, *, alpha=0.05, nsim=1000, groups=None, generator=None, max_elements=10_000_000)` returns Monte Carlo Wald power and standard errors from batched float64 binomial or Poisson IRLS, with nonconverged and separated fit counts (P2 gate §111–§113).


`compare_designs(F, designs, *, region=None, effect=1.0, alpha=0.05, quantiles=(0.0, 0.25, 0.5, 0.75, 1.0), criterion="D", generator=None)`

Compare at least two unstructured designs (1-D int64 candidate IDs, repeats allowed) or Python integer run sizes, generated sequentially with `optimal_design` and one shared generator. Returns `ids`, run counts `n`, relative total-information D/A/I/G `efficiency` tensors (first design is 1; higher is better), per-coefficient `power`, `fds_quantiles` and sorted unscaled prediction-variance `fds` curves over `region` (default F). CPU float64; each design needs n > p, and the region must contain a nonzero row. Structured, Bayesian and model-robust comparisons are outside this API (P2 gate §99–§101).

`fedorov_exchange(F: torch.Tensor, ids: torch.Tensor, *, max_iter: int = 100, tile_size: int = 64, allow_repeats: bool = False, max_elements: int = 1_000_000) -> dict[str, object]`

Run directly verified one-row D exchanges from supplied IDs.

`score_two_swaps(F: torch.Tensor, ids: torch.Tensor, *, tile_size: int = 64, max_elements: int = 1_000_000) -> dict[str, object]`

Score legal simultaneous two-row D exchanges without updating the design.

`k2_exchange(F: torch.Tensor, ids: torch.Tensor, *, max_iter: int = 100, tile_size: int = 64, max_elements: int = 1_000_000, _free_positions: torch.Tensor | None = None) -> dict[str, object]`

Run deterministic one-/two-swap D search from supplied IDs; `_free_positions` is the private augmentation hook.

`d_optimal_design(F: torch.Tensor, n: int, *, fixed_ids: list[int] | tuple[int, ...] | torch.Tensor | None = None, restarts: int = 10, generator: torch.Generator | None = None, max_iter: int = 100, tile_size: int = 64, max_elements: int = 1_000_000) -> dict[str, object]`

Return the best seeded feasible D restart, its IDs, objective and conservative D-efficiency bound. `fixed_ids` accepts at most `n` distinct IDs; with exactly `n`, the call only evaluates the given design (§80).

`optimal_design(F: torch.Tensor, n: int, *, criterion: str | dict[str, float] = "D", fixed_ids: list[int] | tuple[int, ...] | torch.Tensor | None = None, restarts: int = 10, generator: torch.Generator | None = None, max_iter: int = 100, max_elements: int = 1_000_000, blocks: list[int] | tuple[int, ...] | None = None, whole_plots: list[int] | tuple[int, ...] | None = None, hard: torch.Tensor | None = None, eta: int | float = 1.0, covariates: torch.Tensor | None = None, alias: torch.Tensor | None = None, alias_weight: float = 1.0, if_possible: list[int] | None = None, tau: float = 1.0, models: list[list[int]] | None = None, model_weights: list[float] | None = None, subplots: list[int] | tuple[int, ...] | None = None, subplot_hard: torch.Tensor | None = None, eta_sub: int | float = 1.0, strip: tuple[int, int] | None = None, row_hard: torch.Tensor | None = None, col_hard: torch.Tensor | None = None, eta_row: int | float = 1.0, eta_col: int | float = 1.0) -> dict[str, object]`

With `subplots` or `strip`, `fixed_ids` fill leading positions and lock touched unit labels; returned IDs are sorted within each subplot or kept in row-major strip order (§120–§121).

Set `models=[[column indices], ...]` for CPU float64 model-robust D: maximise the weighted geometric mean of per-model D-efficiencies, with n at least the number of columns in their union. Positive `model_weights` are normalised (equal by default); `fixed_ids` are honoured. Results include the robust objective and dual floor plus `model_efficiency_lower_bounds` in model order. Only unstructured string D is supported, without `if_possible` (P2 gate §96–§98).

Set `if_possible=[column indices]` and finite positive `tau` for CPU float64 Bayesian D or I designs, including n below the total column count. Potential columns are residualised on the primary columns and scaled to range 2 (DuMouchel–Jones); `scaled_features` returns that model. `objective` is log det(XᵀX + K/τ²) for D or tr((XᵀX + K/τ²)⁻¹ W) for I, W from the real scaled candidates. Real `fixed_ids` are retained; `efficiency_lower_bound` uses P2 gate §93.4–§93.5. Structured, alias and compound options are incompatible. With `if_possible=None`, existing behavior is unchanged.

With `alias=G`, maximise `(1/p) log det(M/n) − alias_weight * ‖A‖²`, where `A = M⁻¹ F[ids]ᵀG[ids]` (§71–§73). `G` must be finite, 2-D, with the same candidate row count, dtype and device as `F`; `alias_weight` is finite and nonnegative (default 1). CPU float64 and `m ≥ n ≥ p` are required. Only string `criterion="D"` is supported; compound criteria, blocks, whole plots, covariates and hard labels raise `ValueError`. The existing compound exchange driver retains `fixed_ids` and returns sorted distinct IDs, `criterion="D"`, the penalised `objective`, `alias_trace=‖A‖²`, and `LOCAL_ALIAS_EXCHANGE` at a local optimum (else `NOT_CERTIFIED`). The efficiency floor bounds D-efficiency relative to the approximate D-optimum; it does not bound the non-concave penalised criterion. `alias=None` preserves existing results. Choose the weight explicitly; the constrained Jones–Nachtsheim form is unsupported.

A dict `criterion={"D": w_D, "A": w_A, "I": w_I}` maximises the weighted log-efficiency criterion (§65–§67). Keys are a nonempty subset of D/A/I; finite nonnegative weights are normalised to sum to one. CPU float64, unstructured designs only: blocks, whole plots and covariates are unsupported. The objective is `(w_D/p) log det(M/n) − w_A log tr(n M⁻¹) − w_I log tr(n B M⁻¹)`, with `B=FᵀF/m`. IDs are sorted and `fixed_ids` retained. Results include the normalised weight dict, `LOCAL_COMPOUND_EXCHANGE` at a local optimum (otherwise `NOT_CERTIFIED`), and a dual efficiency floor relative to the compound approximate optimum. Zero-weight terms are omitted; reference optima are not computed.


`covariates=Z` supports CPU float64 D/A/I for finite `(n, c)` fixed per-run columns with full-rank `[1 Z]`, `m ≥ n ≥ 1+c+p`, and no intercept in F (§62–§63). It cannot combine with `blocks` or `whole_plots`. IDs remain in run order, `fixed_ids` occupy leading runs, and the input `covariates` is returned unchanged. Objectives use the projected factor information, with centered candidate moments for I; `LOCAL_COVARIATE_EXCHANGE` certifies exchange/interchange local optimality and the dual efficiency floor compares with the unstructured centered approximate optimum. Covariate diagnostics remain open.


`fixed_ids` accepts at most `n` distinct IDs; with exactly `n`, the call only evaluates the given design (§80). Return the best D/A/I restart with the selected criterion's objective, efficiency lower bound and local numerical certificate. CPU float64 supports fixed blocks and whole plots together: each block is a union of consecutive plots, `eta > 0`, and features omit the intercept. `fixed_ids` fill leading positions; fixed plots retain their hard label. Results include both layouts and the centered-candidate dual floor. The local certificate covers within-plot exchanges and greedy relabels; combined diagnostics are not yet supported.

Set `subplots`, `subplot_hard` and `eta_sub` for CPU float64 split-split-plot D/A/I: subplots nest within whole plots and align with every whole-plot boundary (P2 gate §102–§103). Results include `subplots` and `eta_sub`; `LOCAL_SPLIT_SPLIT_PLOT_EXCHANGE` covers within-subplot exchanges and greedy subplot/whole-plot relabels. The OLS dual efficiency floor remains conservative. See the [split-split-plot guide](industrial.md#split-split-plot-designs); blocks, covariates, alias, Bayesian and model-robust options are unsupported.

With `strip=(r, c)`, `row_hard`, `col_hard`, `eta_row` and `eta_col`, CPU float64 D/A/I search uses an `r × c` row-major grid with `r*c = n`. The `LOCAL_STRIP_PLOT_EXCHANGE` certificate covers the local exchanges and the OLS dual efficiency floor remains conservative (§105). Whole plots, subplots, blocks, covariates, alias, Bayesian, model-robust and compound criteria are excluded; see the [strip-plot guide](industrial.md#strip-plot-designs).

## Least-squares analysis

`fit_least_squares(X, Y, *, terms=None, intercept=True)`

`residual_bootstrap(X, y, *, B=999, level=0.95, generator=None, indices=None, max_elements=10_000_000)` returns replicate coefficients and percentile intervals; `fit_least_squares_batched(X, Y)` returns coefficients and SEs over designs (§143–§144).

Fit float64 full-rank OLS with one QR for `(n,)` or `(n, J)` responses (`n > p`, identical dtype/device). Returns coefficients, SEs, t/p, residual variance/df, sequential type I ANOVA, lack-of-fit vs pure error when replicated, leverage, internally studentized residuals and Cook distances and the shared `qr_r` factor. `terms` is a tuple of positive column counts; `None` means one column each. With `intercept=True`, the first term is assumed to be the constant column alone and omitted from ANOVA. Leverage within 10 eps of 1 is set to 1 with NaN diagnostics. CPU/CUDA share code; p-values have absolute accuracy only, degrading at large df (gate §123–§124). No formula parser, rank-deficient fits, weighted/GLS/REML fits.

## Prediction profiler data

`predict_least_squares(fit, X0, *, level=0.95)`

For a single-response `fit_least_squares` result and float64 model rows `X0` of shape `(m, p)` in the original coding, return `fit`, `se` (both `(m,)`), `ci`, `pi` (both `(m, 2)`) and scalar Student quantile `t`. Requires `0.5 <= level < 1`; multi-response fits raise `ValueError`. Unweighted intervals only, CPU float64; uses the saved QR factor (§139).

`prediction_trace(fit, rows, f0, j, grid, *, level=0.95)`

Return the same predictions along factor `j` on `grid`, holding the other factors at `f0`. The caller supplies `rows(F)` mapping factor settings to model rows. See the [guide](industrial.md#prediction-at-new-points-and-effect-traces) and [R comparison](https://github.com/JohnnyZPiggy/TorchOED/tree/main/reports/w18-predict). No plotting or formula parsing.

## REML analysis

`fit_reml(X, y, groups)`

Fit a CPU float64 random-intercept REML model (§136–§138): full-rank `(n, p)` X with `n > p`, response `(n,)`, and a tuple of 1–3 integer grouping label tensors `(n,)`. Labels may be noncontiguous. Returns `coef`, `se`, Satterthwaite `df`, `t`, `variance` (groupings in input order, then residual), `loglik` (lme4 REML convention) and `iterations`. Dense autograd Newton with Fisher-scoring fallback; no timing claim. Duplicate partitions, one row per level, and groupings spanned by X raise `ValueError`; a group variance approaching zero raises `ValueError` naming the grouping. Nonconvergence raises `RuntimeError` with the gradient norm. No random slopes, boundary estimates, Kenward–Roger df, ML, p-values or GPU support. See the [REML guide](industrial.md#analysing-blocked-and-split-plot-results-reml).

`predict_reml(fit, X0, *, level=0.95)`

Population-level fixed-effect predictions from `fit_reml` for float64 `(m, p)` rows in the fit's column coding (§146–§148, #640). Returns `fit`, `se`, Satterthwaite `df`, two-column `ci` and rowwise t critical values `t`; requires `0.5 ≤ level < 1`. Confidence intervals are Satterthwaite approximations; no BLUPs or new-observation prediction intervals. `fit_reml` also returns `cov` `(p, p)`, `cov_grad` `(G+1, p, p)` and `variance_cov` `(G+1, G+1)`, indexed in `variance` order (groupings, then residual). `prediction_trace` dispatches to this function for REML fits. CPU float64; t-quantile relative accuracy is observed at 1e-12 for df 0.5–300 and level 0.5–0.999; no claim beyond df 10⁴ or above level 0.999.

### `orthogonal_array(levels, *, device=None, max_elements=1_000_000)`

Strength-2 integer orthogonal arrays with factor levels in input order: one prime power, optionally mixed with its prime, using GF(q) replacement or two-level Plackett–Burman. Returns int64 labels starting at zero; run size is minimal within the family, not globally. Mixed primes and strength ≥ 3 are unsupported. See [gate §128–§130](https://github.com/JohnnyZPiggy/TorchOED/blob/main/docs/P2_GATE.md).

### `covering_array(k, v, *, strength=2, device=None, max_elements=1_000_000)`

Returns deterministic int64 covering arrays. The run size is optimal for binary strength 2 (Kleitman–Spencer) and for prime-power v with strength 2/3 and strength ≤ k ≤ v + 1 (index 1). Otherwise, for strength 2/3, 2 ≤ v ≤ 6 and k ≤ 100, it returns the general family H (index-1 bases, density greedy, products, doubling, row deletion), whose run size is not optimal in general: for strength 3, v = 6, k ≥ 50 it is 1.26–1.38× the NIST IPOG-F sizes. Other inputs raise ValueError. The element budget is checked before construction for the optimal families and on the result for family H. See [gate §131–§135](https://github.com/JohnnyZPiggy/TorchOED/blob/main/docs/P2_GATE.md).


## Desirability and multi-response optimisation

`d_max(y, low, high, scale=1.0)`, `d_min(y, low, high, scale=1.0)`, `d_target(y, low, target, high, low_scale=1.0, high_scale=1.0)`

Return Derringer–Suich desirabilities of the same shape as float64 `y`. Thresholds must be ordered and shape exponents positive. `d_overall(*d)` returns the geometric mean of equal-shape individual values; a zero individual makes the overall value zero. The target uses the lower branch at the join (§140–§141).

`maximize_desirability(overall, lower, upper, *, starts=None)`

CPU float64 box maximisation: `overall` maps `(m, k)` factor settings to `(m,)` desirabilities using torch operations. Bounds are length-k tensors, strictly ordered; optional starts have shape `(s, k)` and lie inside the box. The default is the 5-per-factor midpoint grid in cartesian-product order. Returns `x` `(k,)`, scalar `value`, every start's final `values` `(s,)`, and accepted-step counts `iterations` `(s,)`; ties select the first start. Sine-transformed BFGS uses weak Wolfe bisection, at most 500 steps and 60 line-search trials; zero desirability, zero/nonfinite gradient or line-search failure stops a start. Nonsmooth convergence is observed; no global guarantee, timing, GPU or plotting claim. See the [guide](industrial.md#desirability-and-multiple-responses) and [published comparison](https://github.com/JohnnyZPiggy/TorchOED/tree/main/reports/w18-desirability).

## Round-and-polish contract (§155)

`round_and_polish(F: torch.Tensor, w: torch.Tensor, n: int, *, max_iter: int = 100, tile_size: int = 64, max_elements: int = 1_000_000) -> dict[str, object]`

`round_and_polish` (#789, §155) composes support-preserving rounding with CPU float64 D-optimal 1-swap polishing of repeated observation events. The returned fields are `ids`, `counts`, `epsilon`, `input_efficiency_bound`, `efficiency_bound` and `search`. Its global D-efficiency lower bound combines the input equivalence certificate, rounding loss and measured determinant improvement. Local search status follows the existing numerical policy. Requires n at least the number of positive input weights. See the [runnable guide](criteria.md#d-rounding-and-polishing).

## Distinct-ID D-efficiency bound (§156)

`distinct_d_efficiency_bound(F: torch.Tensor, ids: torch.Tensor, *, max_elements: int = 1_000_000) -> torch.Tensor`

Returns a post-hoc D-efficiency lower bound against the best design using n distinct candidate IDs from F. It sums the n largest candidate leverages instead of n times the maximum leverage. Inputs follow exact_information's distinct-ID and matched-batch conventions; the information must meet the existing numerical-SPD policy. Output is a scalar tensor, or one value per batch. Float64 values are not interval certificates. This bound does not apply to unrestricted approximate weights or repeated observation events. No search or stopping rule is changed.

## Block and crossover designs

`block_design_diagnostics(design: torch.Tensor, v: int) -> dict[str, torch.Tensor | float | bool]`

Takes an int64 (b, k) array of treatment labels 0..v−1 and returns the incidence, replications, concurrences, the information matrix C = diag(r) − N Nᵀ/k, the canonical efficiency factors, the A-, D- and E-efficiency factors, `connected` and `is_bibd`. For a BIBD every efficiency factor equals v(k−1)/(k(v−1)).

`cyclic_block_design(v: int, initial_blocks: list[list[int]]) -> torch.Tensor`

Develops each initial block cyclically mod v and returns the int64 (b, k) design; a perfect difference set such as (7, [[0, 1, 3]]) gives a BIBD.

`alpha_design(v: int, k: int, r: int, *, alpha: torch.Tensor | None = None, restarts: int = 8, max_iter: int = 100, generator: torch.Generator | None = None) -> dict[str, object]`

Constructs a resolvable α-design for `v = s * k` treatments in `r` replicates of `s` blocks of size `k` from a generating array `alpha`, evaluating its DFT efficiency spectrum and universal A-efficiency bound `U = v(k - 1) / (k(v - 1))` (P4_GATE §170). When `alpha` is omitted, runs multi-start single-entry exchange over normalized generating arrays and returns `blocks`, `replicate`, `alpha`, `efficiency_factors`, `A_efficiency`, `upper_bound`, `ratio` and `iterations`.

`williams_design(t: int) -> torch.Tensor`

Returns the Williams crossover design for t treatments: t sequences for even t, 2t for odd t, columns are periods; every treatment is preceded by every other treatment equally often.

`carryover_counts(design: torch.Tensor, t: int) -> torch.Tensor`

Returns the (t, t) int64 counts of treatment c immediately following treatment a within a sequence.

`intrablock_analysis(y: torch.Tensor, design: torch.Tensor, v: int) -> dict[str, torch.Tensor | int]`

Intrablock analysis of a connected equal-block-size design: adjusted treatment totals, effects (summing to zero), block-adjusted treatment, block and error sums of squares with degrees of freedom, F and its p-value.

`space_filling_diagnostics` also returns `wd2`, the wrap-around L2 discrepancy (square root of WD², Hickernell 1998).

## Continuous designs

`box_certificate(X: torch.Tensor, weights: torch.Tensor, criterion: str = "D", *, B: torch.Tensor | None = None, depth: int = 3, max_elements: int = 10_000_000) -> dict[str, float]`

Certifies full quadratic designs on [-1, 1]^k by the Bernstein enclosure in P4_GATE §166, for D, A or I criteria.
Returns the sensitivity upper bound, efficiency bound and criterion value as Python floats.
Memory is (5 · 2^depth)^k entries; float64 bounds are not interval certificates.
Only full quadratic models (q=2, sensitivity coordinate degree n=4) are supported.

`ball_certificate(X: torch.Tensor, weights: torch.Tensor, criterion: str = "D", *, B: torch.Tensor | None = None, depth: int = 3, max_elements: int = 10_000_000) -> dict[str, float]`

Certifies full quadratic designs on the closed unit ball {‖x‖ ≤ 1} by the dyadic-box Bernstein enclosure in P4_GATE §173, for D, A or I criteria.
Returns the sensitivity upper bound, efficiency bound and criterion value as Python floats; convergence is O(2^-depth) (slower than on the cube).
Float64 bounds are not interval certificates; memory is at most `max_elements` coefficients per tile.

`simplex_certificate(X: torch.Tensor, weights: torch.Tensor, criterion: str = "D", *, B: torch.Tensor | None = None, depth: int = 3, max_elements: int = 10_000_000) -> dict[str, float]`

Certifies full quadratic designs on the standard simplex {x ≥ 0, ∑ x_i ≤ 1} by the Kuhn-mesh degree-4 Bernstein enclosure in P4_GATE §173, for D, A or I criteria.
Returns the sensitivity upper bound, efficiency bound and criterion value as Python floats; convergence is O(4^-depth) with cost O(2^(k·depth) D²), D = comb(k + 4, 4).
Float64 bounds are not interval certificates; memory is bounded by `max_elements`.

`continuous_design(k: int, criterion: str = "D", *, B: torch.Tensor | None = None, X0: torch.Tensor | None = None, tol: float = 1e-6, max_iter: int = 200, depth: int = 3, max_depth: int = 6, max_elements: int = 10_000_000) -> dict`

Vertex-direction optimization uses Bernstein point selection and fresh whole-cube float64 bounds (§168); I requires positive-definite B.
Returns support, weights, value, upper bound, efficiency bound, depth, iterations and stopping reason, including unmet targets at caps.

## Discrete choice designs

`mnl_information(X: torch.Tensor, beta: torch.Tensor) -> torch.Tensor`

`choice_error(X: torch.Tensor, beta: torch.Tensor, criterion: str = "D", *, model: str = "mnl") -> float`

`maxdiff_information(X: torch.Tensor, beta: torch.Tensor, model: str = "sequential") -> torch.Tensor`

Computes the multinomial logit Fisher information matrix and local or Bayesian D-/A-error (DB-/AB-error) for float64 choice designs of shape `(S, J, p)` with `J >= 2`, following `docs/P4_GATE.md` §167.
`mnl_information` accepts 1-D `(p,)` or 2-D `(R, p)` parameters and preserves autograd; `choice_error` returns `math.inf` if any draw has a non-positive-definite information matrix.
`idefix` conventions (A-error scaling, non-finite draws, no-choice reporting) are not yet verified (§167).
`maxdiff_information` (`J >= 3`) is the best–worst (MaxDiff) information: `model="sequential"` (best by MNL, then worst among the rest) or `"paired"` (all ordered best–worst pairs), following `docs/P4_GATE.md` §171; `model="sequential"` or `"paired"` in `choice_error` and `choice_design` uses it in place of `mnl_information`.

`choice_design(candidates: torch.Tensor, n_sets: int, n_alts: int, beta: torch.Tensor, criterion: str = "D", *, restarts: int = 5, max_iter: int = 50, generator: torch.Generator | None = None, model: str = "mnl") -> dict[str, object]`

Multi-start single-row exchange search over float64 candidate rows `(m, p)` minimizing local or Bayesian D-/A-error (`docs/P4_GATE.md` §167) with distinct alternatives per choice set.
Returns `ids`, `X`, `error`, `iterations` and `converged` for the best restart; results are locally optimal for single-row exchanges only.

## Bayesian design

`linear_gaussian_eig(X, prior_covariance, noise_sd=1.0)`

Closed-form expected information gain (in nats) for the linear-Gaussian model `y = X θ + ε` with `θ ~ N(μ, Σ)` and `ε ~ N(0, noise_sd² I)`.
Accepts a single design `X` of shape `(n, p)` or batched designs `(..., n, p)` with SPD `(p, p)` `prior_covariance`, returning a tensor of shape `X.shape[:-2]`.

`greedy_eig_design(F, prior_covariance, n, noise_sd=1.0)`

Greedy sequential selection of `n` candidate rows (repeats allowed) from `F` of shape `(m, p)` maximizing linear-Gaussian EIG under `θ ~ N(μ, Σ)` and `ε ~ N(0, noise_sd² I)`.
Returns `{"ids": LongTensor (n,), "gains": tensor (n,), "eig": scalar}` using the rank-one Sherman–Morrison posterior covariance update.

`nmc_eig(log_likelihood, theta, y, theta_inner)`

Nested Monte Carlo EIG estimator in nats (Ryan 2003; Rainforth et al. 2018) from outer prior draws `theta` `(N, p)`, simulated outcomes `y` `(N, ...)`, and inner draws `theta_inner` `(M, p)` or `(N, M, p)`.
Returns `{"eig": scalar, "se": scalar}` where `eig` has upward bias decreasing in `M` and `se` is the outer-sample Monte Carlo standard error.

`pce_eig(log_likelihood, theta, y, theta_contrast)`

Prior contrastive EIG lower bound in nats (Foster et al. 2019, 2020) with outer prior draws `theta` `(N, p)`, outcomes `y` `(N, ...)`, and contrastive draws `theta_contrast` `(L, p)` or `(N, L, p)`.
Returns `{"eig": scalar, "se": scalar}` with downward bias decreasing in `L`, every term bounded above by `log(L + 1)`, and outer-sample MC standard error `se`.

`posterior_eig_bound(log_q, log_prior, theta, y)`

Variational posterior (Barber–Agakov) EIG lower bound in nats (`docs/P7_GATE.md` §179) from joint prior-predictive draws `theta` `(N, d)` and `y` `(N, n)`.
Returns `{"eig": scalar, "se": scalar}` with `E[eig] <= EIG` for `log_q` fixed independently of the evaluation samples (same-sample fitting can reverse the bias); `se` is the MC standard error of the bound.

`marginal_eig_bound(log_likelihood, log_q, theta, y)`

Variational marginal EIG upper bound in nats (`docs/P7_GATE.md` §179) from joint prior-predictive draws `theta` `(N, d)` and `y` `(N, n)`, with `log_likelihood(y, theta[:, None, :])[:, 0]` and marginal `log_q(y)`.
Returns `{"eig": scalar, "se": scalar}` with `E[eig] >= EIG` for `log_q` fixed independently of the evaluation samples (same-sample fitting can reverse the bias); `se` is the MC standard error of the bound.

`gradient_design(objective, X0, *, lower=-1.0, upper=1.0, steps=500, lr=0.05)`

Maximizes a differentiable scalar `objective(X)` over the box `lower <= X <= upper` by projected Adam ascent (local method; use multiple starts for nonconcave objectives, or fixed Monte Carlo samples with reparameterized `y` for EIG bounds).
Returns `{"design": best_X, "value": best_value, "history": tensor}` where `history` has length `steps + 1` starting from `X0`.

`policy_eig_bounds(policy, simulate, log_likelihood, prior_sample, *, T: int, L: int, n: int, generator: torch.Generator | None = None) -> dict[str, float]`

Sequential PCE/NMC bounds on total policy expected information gain in nats (`docs/P7_GATE.md` §196), returning `spce`, `spce_se`, `snmc` and `snmc_se`. Satisfies `E[spce] <= I_T(π) <= E[snmc]` in expectation (not for a realized sample), with standard errors assuming independent contrast draws per outer trajectory.

`spce_policy_design(policy: torch.nn.Module, simulate, log_likelihood, prior_sample, *, T: int, L: int, n: int, steps: int, lr: float = 0.01, n_eval: int | None = None, generator: torch.Generator | None = None) -> dict[str, float | int | torch.Tensor]`

Trains a sequential design policy by pathwise sPCE gradients (`docs/P7_GATE.md` §199 (a)), returning `spce`, `spce_se`, `snmc`, `snmc_se`, `history` and `steps`. Biased-low training values in `history` are sPCE bounds (§196), not `I_T`; final bounds use fresh float64 Monte Carlo draws with SE from independent contrasts (§199 (d)).

`infonce_eig_bound(critic, theta: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]`

InfoNCE critic EIG lower bound in nats (`docs/P7_GATE.md` §201), returning `eig` and batch-level `se` with `E[eig] <= min(EIG, log K)`. Evaluates `critic(theta[:, :, None, :], y[:, None, :, :])` -> `(n, K, K)`; valid for a critic fixed independently of evaluation batches (use holdout batches).

`nwj_eig_bound(critic, theta: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]`

NWJ (f-divergence) critic EIG lower bound in nats (`docs/P7_GATE.md` §201), returning `eig` and batch-level `se` with `E[eig] <= EIG` (`K >= 2`). Evaluates `critic(theta[:, :, None, :], y[:, None, :, :])` -> `(n, K, K)`; valid for an independent critic (use holdout batches) and may be heavy-tailed for poor critics.

`infonce_policy_design(policy: torch.nn.Module, critic: torch.nn.Module, simulate, prior_sample, *, T: int, K: int, n: int, steps: int, lr: float = 0.01, n_eval: int | None = None, generator: torch.Generator | None = None) -> dict[str, float | int | torch.Tensor]`

Jointly trains a sequential design policy and InfoNCE critic for implicit models by Adam ascent (`docs/P7_GATE.md` §208). Training values in `history` are biased-low bounds / optimistic on training batches and are not certified bounds; final `infonce` and `infonce_se` are evaluated on fresh float64 batches with frozen parameters satisfying `E[infonce] <= min(I_T, log K)` (§208 (c)). Returns `infonce`, `infonce_se`, `history` and `steps`.

`population_fim(model, times: torch.Tensor, beta: torch.Tensor, omega2: torch.Tensor, *, sigma_add2: float = 0.0, sigma_prop2: float = 0.0, residual: str = "additive", reduced: bool = True) -> torch.Tensor`

First-order (FO) population Fisher information matrix for one individual (`docs/P8_GATE.md` §207; FO only, no FOCE), returning a float64 tensor ordered as `(beta, omega2, residual_variances)`.

`sensor_a_certificate(U: torch.Tensor, weights: torch.Tensor, k: int, *, gamma_half, gamma_norm_bound: float, sigma: float = 1.0, probes: int | None = None, eps: float = 0.1, delta: float = 0.05, cg_tol: float = 1e-8, cg_max_iter: int = 1000, generator: torch.Generator | None = None) -> dict[str, torch.Tensor | float | int]`

Matrix-free A-optimal sensor-placement certificate (`docs/P8_GATE.md` §209); float64 bounds, not interval certificates (`efficiency_lower` holds with probability `>= 1 - delta` for fresh probes and certified `gamma_norm_bound`). Returns `gap_upper`, `phi_lower`, `efficiency_lower`, `c_lower`, `c_upper`, `probes`, `delta` and `cg_iterations`.

`power_means(d: float, n: int | None = None, *, alpha: float = 0.05, power: float | None = None, kind: str = "two-sample") -> dict[str, float | int]`

Exact noncentral-t power or sample size for one-sample, two-sample, or paired means; returns `n`, `power`, `df`, and `noncentrality`.

`power_proportions(h: float, n: float | None = None, *, alpha: float = 0.05, power: float | None = None, kind: str = "two-sample") -> dict[str, float]`

Normal-approximation power or sample size for one- or two-sample proportions using Cohen's `h`; returns `n`, `n_ceil`, and `power`.

`cohen_h(p1: float, p2: float) -> float`

Arcsine effect size `2 * (arcsin(sqrt(p1)) - arcsin(sqrt(p2)))` for two proportions.

`group_sequential_bounds(information_fractions: torch.Tensor, alpha: float = 0.025, spending: str = "OF", *, gamma: float | None = None, n_nodes: int = 128, truncation: float = 10.0) -> dict[str, torch.Tensor]`

One-sided alpha-spending efficacy boundaries (`docs/P10_GATE.md` §213; Lan–DeMets OF/Pocock, Hwang–Shih–DeCani); returns `bounds`, `increments`, and `cumulative_alpha`.

`group_sequential_power(bounds: torch.Tensor, information_fractions: torch.Tensor, drift: float, *, n_nodes: int = 128, truncation: float = 10.0) -> dict[str, torch.Tensor | float]`

Group-sequential crossing probabilities, total power, and drift derivative (`docs/P10_GATE.md` §213); returns `crossing`, `power`, and `dpower_dmu`.

`group_sequential_inflation(bounds: torch.Tensor, information_fractions: torch.Tensor, alpha: float = 0.025, power: float = 0.9, *, n_nodes: int = 128, truncation: float = 10.0) -> float`

Sample-size inflation factor relative to a fixed-sample z-test (`docs/P10_GATE.md` §213).

`regret_robust_design(F: Sequence[torch.Tensor], criterion: str = "A", *, objective: str = "relative", B: Sequence[torch.Tensor] | None = None, opt_bounds: torch.Tensor | None = None, delta: float = 1e-8, steps: int = 20000, tol: float = 1e-6) -> dict[str, torch.Tensor | float | int | str]`

Minimax-regret or relative-efficiency robust A/I design by mirror-prox (`docs/P9_GATE.md` §210); returns `weights`, `lam`, `lower`, `upper`, `gap`, `worst_efficiency_lower`, `opt_bounds`, `iterations`, and `reason`.

`sensor_a_placement(K: torch.Tensor, K2: torch.Tensor, trace_gamma: float, k: int, *, sigma: float = 1.0, tol: float = 1e-8, max_iter: int = 2000, max_swaps: int = 1000) -> dict[str, torch.Tensor | float | int | str]`

Small-side A-optimal sensor placement with greedy/top-k + 1-swap rounding (`docs/P8_GATE.md` §214); returns `weights`, `value`, `lower`, `gap`, `subset`, `binary_value`, `loss`, `loss_bound`, `start`, `greedy_value`, `greedy_bound`, `topk_value`, `swaps`, `iterations`, and `reason`.

`box_a_bound(F0: torch.Tensor, J0: torch.Tensor, H: torch.Tensor, weights: torch.Tensor, half_widths: torch.Tensor, *, reference_weights: torch.Tensor | None = None) -> dict[str, float]`

A-efficiency lower bound over a parameter box (`docs/P9_GATE.md` §215); returns `E`, `eta`, `l_a`, `lower`, `lower_reference`, `lower_self`, and `upper`.

`input_spectrum_design(b: torch.Tensor, f: torch.Tensor, *, omegas: torch.Tensor | None = None, n_grid: int = 256, sigma: float = 1.0, tol: float = 1e-6, max_iter: int = 100000, criterion: str = "D", L: torch.Tensor | None = None, omega_c: float | None = None) -> dict[str, torch.Tensor | float | int]`

Frequency-domain D- (§211) or L/c-optimal (§217) input spectrum for SISO output-error models (`docs/P8_GATE.md`); returns `omegas`, `weights`, `amplitudes`, `information`, `value`, `efficiency_bound`, and `iterations`.

`input_spectrum_refine(b: torch.Tensor, f: torch.Tensor, *, start: dict[str, torch.Tensor | float | int] | None = None, sigma: float = 1.0, tol: float = 1e-10, max_iter: int = 500, criterion: str = "D", L: torch.Tensor | None = None, omega_c: float | None = None) -> dict[str, torch.Tensor | float | int]`

Refine a D- or L/c-optimal OE spectrum and report a float64 continuum efficiency bound up to rounding (`docs/P8_GATE.md` §244–§245).

`block_randomization(n: int, ratio: tuple[int, ...] = (1, 1), block_sizes: tuple[int, ...] = (4,), *, generator: torch.Generator | None = None) -> dict[str, torch.Tensor]`

Permuted-block randomization with fixed or randomly chosen block sizes; returns `assignment`, `block`, and `block_size`.

`stratified_randomization(strata: torch.Tensor, ratio: tuple[int, ...] = (1, 1), block_sizes: tuple[int, ...] = (4,), *, generator: torch.Generator | None = None) -> dict[str, torch.Tensor]`

Independent permuted-block randomization within each stratum; returns `assignment`, `block`, and `stratum_block_index`.

`select_subset(X: torch.Tensor, k: int, *, ridge: float = 1.0, max_swaps: int = 200, relax_iter: int = 500, tol: float = 1e-6, criterion: str = "D", B: torch.Tensor | None = None) -> dict[str, torch.Tensor | float | int | str]`

D- (§198 (d)/§205) or V-optimal (§219, with target matrix `B`) subset selection on embeddings via greedy + 1-swap and Frank–Wolfe upper bound (`docs/P10_GATE.md`); returns `subset`, `value`, `greedy_value`, `upper`, `loss`, `swaps`, `iterations`, and `reason`.

`wasserstein_nature(ell: torch.Tensor, pi: torch.Tensor, cost: torch.Tensor, eps: float) -> dict[str, torch.Tensor | float]`

Exact finite-support Wasserstein-ball nature subproblem (`docs/P9_GATE.md` §212); returns `value`, `lam`, `Q`, `gamma`, and `transport_cost`.

`wasserstein_robust_design(F: torch.Tensor, logdet_opt: torch.Tensor, pi: torch.Tensor, cost: torch.Tensor, eps: float, *, delta: float = 0.001, iters: int = 20000, step: float | None = None) -> dict[str, torch.Tensor | float | int]`

Wasserstein-robust D-optimal design by projected supergradient (`docs/P9_GATE.md` §212); returns `weights`, `Q`, `Q_bar`, `value`, `upper`, and `iterations`.

`msprt_tau2(v: float, horizon: int, alpha: float = 0.05) -> float`

Fixed-horizon optimal mixing variance `tau2` for the Gaussian mixture-SPRT (`docs/P10_GATE.md` §216 (d)).

`always_valid_test(x: torch.Tensor, *, v: float, theta0: float = 0.0, tau2: float | None = None, horizon: int | None = None, alpha: float = 0.05) -> dict[str, torch.Tensor | float | int | bool]`

Mixture-SPRT always-valid p-values and confidence sequences (`docs/P10_GATE.md` §216); returns `log_lambda`, `p_value`, `radius`, `lower`, `upper`, `reject`, `stop`, and `tau2`.

`population_design(model, time_grid: torch.Tensor, n_samples: int, beta: torch.Tensor, omega2: torch.Tensor, *, sigma_add2: float = 0.0, sigma_prop2: float = 0.0, residual: str = "additive", reduced: bool = True, tol: float = 1e-6, max_iter: int = 20000) -> dict[str, torch.Tensor | float | int]`

D-optimal population PK/PD sampling schedules under the FO FIM (`docs/P8_GATE.md` §207 (b)); returns `schedules`, `support`, `weights`, `information`, `value`, `efficiency_bound`, and `iterations`.

`always_valid_bernoulli(treatment: torch.Tensor, control: torch.Tensor, *, a: float = 1.0, alpha: float = 0.05) -> dict[str, torch.Tensor | int | bool]`

Exact Beta-mixture always-valid test and confidence sequence for two Bernoulli arms (`docs/P10_GATE.md` §221); returns `discordant`, `positive`, `log_lambda`, `p_value`, `pi_lower`, `pi_upper`, `delta_lower`, `delta_upper`, `reject`, and `stop`.

`ancova_power(delta: float, n: int | None = None, *, k: int = 1, r2: float = 0.0, sigma_y: float = 1.0, alpha: float = 0.05, power: float | None = None, nodes: int = 128) -> dict[str, int | float]`

Exact unconditional ANCOVA/CUPED power or minimal equal-arm sample size (`docs/P10_GATE.md` §218 (b)–(e)); returns `n`, `power`, `df`, `variance_factor`, and `cuped_variance`.

`cuped_estimate(y: torch.Tensor, treatment: torch.Tensor, X: torch.Tensor) -> dict[str, torch.Tensor | float | int]`

Pooled-slope ANCOVA/CUPED OLS estimator `y ~ 1 + T + X` (`docs/P10_GATE.md` §218 (b)); returns `effect`, `se`, `t`, `df`, `p_value`, and `slope`.

`dpp_batch(X: torch.Tensor, k: int, *, mode: str = 'sample', given: torch.Tensor | None = None, generator: torch._C.Generator | None = None, rank_tol: float = 1e-10, ridge: float = 0.0) -> dict[str, torch.Tensor | float | int]`

Exact dual k-DPP sampler, conditioning, and greedy MAP with certificates (`docs/P10_GATE.md` §222); returns `indices`, `log_normalizer`, and `rank` (plus `objective`, `upper`, and `gap` in `mode='map'`). `ridge=λ > 0` samples / maximizes the ridge k-DPP with kernel XXᵀ + λI (`docs/P10_GATE.md` §230); `given` is not supported with `ridge > 0`.

`evaluation_subset(X: torch.Tensor, n: int, *, weights: torch.Tensor | None = None, mix: float = 1.0, generator: torch.Generator | None = None) -> dict[str, torch.Tensor]`

Draw a fixed-size evaluation sample using simple random or conditional Poisson sampling and return the selected indices, inclusion probabilities, and selected pair inclusions (`docs/P10_GATE.md` §238).

`evaluation_estimate(X: torch.Tensor, scores: torch.Tensor, sample: dict[str, torch.Tensor], coef: torch.Tensor) -> dict[str, torch.Tensor | float]`

Return the difference estimate, Sen–Yates–Grundy variance estimate, and standard error using an independently fixed coefficient (`docs/P10_GATE.md` §238).

`group_sequential_futility(information_fractions: torch.Tensor, alpha: float = 0.025, beta: float = 0.1, *, efficacy: str = 'OF', efficacy_gamma: float | None = None, futility: str = 'HSD', futility_gamma: float | None = -2.0, binding: bool = False, n_nodes: int = 128, truncation: float = 10.0) -> dict[str, torch.Tensor | float]`

One-sided group-sequential efficacy and beta-spending futility bounds (`docs/P10_GATE.md` §223); returns `efficacy`, `futility`, `drift`, `inflation`, `alpha_increments`, `beta_increments`, and `bracket`.

`always_valid_bernoulli_plan(p_treatment: float, p_control: float, *, n: int | None = None, power: float | None = None, a: float = 1.0, alpha: float = 0.05) -> dict[str, float | int]`

Power and sample-size planning for the exact Beta-mixture Bernoulli always-valid test (`docs/P10_GATE.md` §224); returns `n`, `power`, `pi`, `q`, and `expected_pairs`.

`always_valid_ttest(x: torch.Tensor, *, m: float = 0.0, g: float | None = None, effect: float | None = None, horizon: int | None = None, alpha: float = 0.05) -> dict[str, torch.Tensor | float | int | bool]`

Scale-invariant Cauchy-mixture always-valid t-test and confidence sequence for unknown variance (`docs/P10_GATE.md` §226); returns `log_e`, `p_value`, `radius`, `lower`, `upper`, `reject`, `stop`, and `g`.
