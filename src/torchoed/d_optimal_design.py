"""Seeded feasible random starts followed by CPU D-optimal VND restarts."""
import torch

from .certificates.finite import _dual_floor
from .criteria import d_optimality
from .information import exact_information, _features
from .solvers.exchange import k2_exchange, _verified_information
from .solvers.exact import (
    _fixed_pool, _linear_exchange, _linear_pair_scores, _linear_scores, _restarts,
)
from .solvers.structured import (
    _block_information, _block_scores, _blocked_design, _compound_design, _covariate_design,
    _nested_information, _split_design, _split_information, _split_ratios, _split_scores,
    _strip_design, _strip_information, _valid_plot_sizes,
)


@torch.no_grad()
def d_optimal_design(F: torch.Tensor, n: int, *, fixed_ids: list[int] | tuple[int, ...] | torch.Tensor | None = None, restarts: int = 10, generator: torch.Generator | None = None, max_iter: int = 100,
                     tile_size: int = 64, max_elements: int = 1_000_000) -> dict[str, object]:
    """Return the best restarted k2_exchange run; see docs/MILESTONE_API_HISTORY.md.
    generator: a CPU torch.Generator, also when F is on CUDA (random starts are drawn on the CPU)."""
    return _exact_design(F, n, "D", fixed_ids, restarts, generator, max_iter, max_elements, tile_size)



@torch.no_grad()
def optimal_design(F: torch.Tensor, n: int, *, criterion: str | dict[str, float] = "D", fixed_ids: list[int] | tuple[int, ...] | torch.Tensor | None = None, restarts: int = 10, generator: torch.Generator | None = None,
                   max_iter: int = 100, max_elements: int = 1_000_000, blocks: list[int] | tuple[int, ...] | None = None,
                   whole_plots: list[int] | tuple[int, ...] | None = None,
                   hard: torch.Tensor | None = None, eta: int | float = 1.0,
                   covariates: torch.Tensor | None = None, alias: torch.Tensor | None = None,
                   alias_weight: float = 1.0, if_possible: list[int] | None = None,
                   tau: float = 1.0, models: list[list[int]] | None = None,
                   model_weights: list[float] | None = None,
                   subplots: list[int] | tuple[int, ...] | None = None,
                   subplot_hard: torch.Tensor | None = None, eta_sub: int | float = 1.0,
                   strip: tuple[int, int] | None = None, row_hard: torch.Tensor | None = None,
                   col_hard: torch.Tensor | None = None, eta_row: int | float = 1.0, eta_col: int | float = 1.0) -> dict[str, object]:
    """D/A/I VND restarts with criterion-specific efficiency floor.

    Set blocks to fixed block sizes for CPU float64 D/A/I search without an intercept.
    Set whole_plots, hard labels and eta for CPU float64 split-plot D/A/I search.
    Set subplots, subplot_hard and eta_sub for a second nested split-plot stratum.
    Set strip=(r, c), row_hard, col_hard and eta_row/eta_col for crossed strip-plot strata.
    Set covariates to fixed per-run columns; ids keep run order and covariates never move.
    For structured designs, fixed_ids fill the leading positions, block by block.
    generator: a CPU torch.Generator, also when F is on CUDA (random starts are drawn on the CPU).
    """
    if strip is not None or row_hard is not None or col_hard is not None:
        if (strip is None or row_hard is None or col_hard is None
                or not isinstance(criterion, str) or criterion not in ("D", "A", "I")
                or any(x is not None for x in (whole_plots, hard, subplots, subplot_hard, blocks,
                                               covariates, alias, if_possible, models))):
            raise ValueError("strip, row_hard, col_hard require D/A/I without other structures")
        return _strip_design(F, n, strip, row_hard, col_hard, eta_row, eta_col,
                             criterion, restarts, generator, max_iter, max_elements, fixed_ids)
    if subplots is not None or subplot_hard is not None:
        if (subplots is None or subplot_hard is None or whole_plots is None or hard is None
                or not isinstance(criterion, str) or criterion not in ("D", "A", "I")
                or any(v is not None for v in (blocks, covariates, alias, if_possible, models))):
            raise ValueError("subplots requires whole_plots/hard and subplot_hard, D/A/I, without other structures")
    if models is not None:
        _features(F, max_elements)
        if F.ndim != 2:
            raise ValueError("models requires a two-dimensional candidate matrix")
        if (not isinstance(criterion, str) or criterion != "D" or
                any(v is not None for v in (blocks, whole_plots, hard, covariates, alias, if_possible))):
            raise ValueError("models requires unstructured string D without if_possible")
        if (not isinstance(models, list) or not models or any(
                not isinstance(c, list) or not c or any(type(i) is not int or not 0 <= i < F.shape[1] for i in c)
                or len(set(c)) != len(c) for c in models)):
            raise ValueError("models must list nonempty distinct column indices")
        weights = [1.]*len(models) if model_weights is None else model_weights
        if (not isinstance(weights, list) or len(weights) != len(models) or
                any(not isinstance(w, (int, float)) or not 0 < w < float("inf") for w in weights)
                or not sum(weights) < float("inf")):
            raise ValueError("model_weights must be finite positive values, one per model")
        weights = [w/sum(weights) for w in weights]
        union = sorted(set(i for c in models for i in c))
        remapped = [[union.index(i) for i in c] for c in models]
        result = _compound_design(F[:, union], n, {}, fixed_ids, restarts, generator, max_iter,
                                  max_elements, models=remapped, model_weights=weights)
        return dict(result, criterion="D", models=models, model_weights=weights)
    if if_possible is not None:
        if (not isinstance(criterion, str) or criterion not in ("D", "I")
                or any(v is not None for v in (blocks, whole_plots, hard, covariates, alias))):
            raise ValueError("if_possible requires unstructured string D or I")
        return _bayesian_design(F, n, if_possible, tau, criterion, fixed_ids,
                                restarts, generator, max_iter, max_elements)
    if alias is not None:
        from fractions import Fraction
        if (not isinstance(alias, torch.Tensor) or alias.ndim != 2 or alias.shape[0] != F.shape[0]
                or alias.dtype != F.dtype or alias.device != F.device or not torch.isfinite(alias).all()
                or not isinstance(alias_weight, (int, float, Fraction)) or not 0 <= alias_weight < float("inf")):
            raise ValueError("alias requires finite matching candidate rows and a finite nonnegative weight")
        if (not isinstance(criterion, str) or criterion != "D" or blocks is not None
                or whole_plots is not None or covariates is not None or hard is not None):
            raise ValueError("alias requires an unstructured string D criterion")
        return _compound_design(F, n, {"D": 1.}, fixed_ids, restarts, generator, max_iter, max_elements, alias, alias_weight)
    if isinstance(criterion, dict):
        from fractions import Fraction
        if (not criterion or not criterion.keys() <= {"D", "A", "I"}
                or any(not isinstance(v, (int, float, Fraction)) or not 0 <= v < float("inf") for v in criterion.values())
                or not 0 < sum(criterion.values()) < float("inf")):
            raise ValueError("compound weights must be finite nonnegative D/A/I values with positive sum")
        if blocks is not None or whole_plots is not None or covariates is not None or hard is not None:
            raise ValueError("compound criteria require an unstructured design")
        weights = {k: float(v/sum(criterion.values())) for k, v in criterion.items()}
        return _compound_design(F, n, weights, fixed_ids, restarts, generator, max_iter, max_elements)
    if covariates is not None:
        if blocks is not None or whole_plots is not None:
            raise ValueError("covariates cannot be combined with blocks or whole_plots")
        if hard is not None:
            raise ValueError("hard requires whole_plots")
        return _covariate_design(F, n, covariates, criterion, fixed_ids, restarts, generator, max_iter, max_elements)
    if (whole_plots is None) != (hard is None):
        raise ValueError("whole_plots and hard must be given together")
    if whole_plots is not None:
        if criterion not in ("D", "A", "I"):
            raise ValueError("whole_plots supports criteria D, A and I")
        return _split_design(F, n, whole_plots, hard, eta, criterion, fixed_ids, restarts, generator, max_iter, max_elements, blocks, subplots, subplot_hard, eta_sub)
    if blocks is not None:
        return _blocked_design(F,n,blocks,criterion,fixed_ids,restarts,generator,max_iter,max_elements)
    if criterion not in ("D","A","I"):
        raise ValueError('criterion must be D, A or I')
    if criterion == "D":
        result = d_optimal_design(F,n,fixed_ids=fixed_ids,restarts=restarts,generator=generator,
                                  max_iter=max_iter,max_elements=max_elements)
        return dict(result,criterion="D",efficiency_lower_bound=result['d_efficiency_lower_bound'])
    return _exact_design(F, n, criterion, fixed_ids, restarts, generator, max_iter, max_elements)


def _exact_design(F, n, criterion, fixed_ids, restarts, generator, max_iter, max_elements, tile_size=None):
    m, p = F.shape
    if type(n) is not int or not m >= n >= p:
        raise ValueError("n must be an int with m>=n>=p")
    if criterion == "D":
        _features(F,max_elements)
    fixed, pool = (None, None) if fixed_ids is None else _fixed_pool(fixed_ids,m,n)
    if criterion != "D":
        # Conservative simultaneous solve, gather and n-by-m score workspace; no m-by-m matrices.
        if 8*m*p+16*n*m+8*p*p > max_elements:
            raise ValueError('insufficient max_elements for linear-criterion workspace')
        B = torch.eye(p,dtype=F.dtype,device=F.device) if criterion=="A" else F.mT@F/m

    def attempt():
        if fixed is None:
            ids = torch.randperm(m, generator=generator)[:n].sort().values
        else:
            ids = torch.cat((fixed, pool[torch.randperm(len(pool), generator=generator)[:n-len(fixed)]])).sort().values
        ids = ids.to(F.device)
        if criterion == "D":
            if _verified_information(F,ids) is None:
                return None
        else:
            M = exact_information(F,ids,max_elements=max_elements)
            try:
                d_optimality(M,max_elements=max_elements)
            except ValueError:
                return None
        free = None if fixed is None else ~torch.isin(ids,fixed.to(F.device))
        if criterion == "D":
            result = k2_exchange(F, ids, max_iter=max_iter, tile_size=tile_size,
                                 max_elements=max_elements, _free_positions=free)
            return ids, result, result['final_objective']
        result = _linear_exchange(F, ids, B, criterion, max_iter, _free_positions=free, max_elements=max_elements)
        return ids, result, result['objective']

    best, best_restart, starts, objectives = _restarts(restarts, attempt)
    rows = F[best['ids']]
    current = (torch.tensor(-best['efficiency_gap_bound']/p,dtype=torch.float64).exp().item()
               if criterion == "D" else best['efficiency_lower_bound'])
    floor = _dual_floor(F,rows.mT@rows,n,criterion,current)
    if criterion == "D":
        best = dict(ids=best['ids'], objective=best['final_objective'], efficiency_gap_bound=best['efficiency_gap_bound'],
                    d_efficiency_lower_bound=floor, stop_reason=best['stop_reason'], certificate=best['certificate'])
    else:
        best['efficiency_lower_bound'] = floor
        best['criterion'] = criterion
    return dict(best,restart_objectives=objectives,best_restart=best_restart,starts=starts)


def next_batch(F: torch.Tensor, run_ids: list[int] | tuple[int, ...] | torch.Tensor, k: int, *,
               criterion: str = "D", restarts: int = 10, generator: torch.Generator | None = None,
               **kwargs: int) -> torch.Tensor:
    """Return sorted new int64 IDs by augmenting run_ids.

    Certificates refer to the full augmented design conditional on run_ids,
    for the current linearization only, rather than the new points alone.
    generator: a CPU torch.Generator, also when F is on CUDA (random starts are drawn on the CPU).
    """
    ids = optimal_design(F, len(run_ids)+k, criterion=criterion, fixed_ids=run_ids if len(run_ids) else None,
                         restarts=restarts, generator=generator, **kwargs)["ids"]
    return ids[~torch.isin(ids, torch.as_tensor(run_ids, dtype=torch.int64))].sort().values


def information_batch(K: torch.Tensor, noise_variance: float, k: int, *, restarts: int = 10,
                      generator: torch.Generator | None = None) -> dict[str, object]:
    """Select distinct IDs by heuristic D exchange (P4_GATE §169).

    K is the latent (noise-free) posterior covariance. The returned information
    gain is recomputed directly; exchange does not guarantee a global optimum.
    """
    if (not isinstance(K, torch.Tensor) or K.ndim != 2 or K.shape[0] != K.shape[1]
            or K.dtype != torch.float64 or not torch.isfinite(K).all()
            or not torch.allclose(K, K.mT)):
        raise ValueError("K must be finite symmetric square float64")
    m = len(K)
    if (type(noise_variance) not in (int, float) or not 0 < noise_variance < float("inf")
            or type(k) is not int or not 1 <= k <= m):
        raise ValueError("require finite noise_variance>0 and integer 1<=k<=m")
    lam, V = torch.linalg.eigh(K)
    F = V*lam.clamp_min(0).sqrt()/noise_variance**0.5
    augmented = torch.cat((F, torch.eye(m, dtype=F.dtype, device=F.device)))
    result = _exact_design(augmented, k+m, "D", list(range(m, 2*m)),
                           restarts, generator, 100, 1_000_000, 64)
    ids = result["ids"][result["ids"] < m].sort().values
    gain = 0.5*torch.linalg.slogdet(torch.eye(k, dtype=K.dtype, device=K.device)
                                   +K[ids][:, ids]/noise_variance).logabsdet
    return dict(ids=ids, gain=float(gain))


def _bayesian_design(F, n, potential, tau, criterion, fixed_ids, restarts, generator, max_iter, max_elements):
    if not isinstance(F, torch.Tensor) or F.ndim != 2 or F.dtype != torch.float64 or F.device.type != "cpu":
        raise ValueError("if_possible requires CPU float64 features")
    _features(F, max_elements)
    m, p = F.shape
    if (not isinstance(potential, list) or not 1 <= len(potential) < p
            or any(type(j) is not int or not 0 <= j < p for j in potential)
            or len(set(potential)) != len(potential)):
        raise ValueError("if_possible must list distinct column indices, with 1 <= len < p")
    if not isinstance(tau, (int, float)) or not 0 < tau < float("inf"):
        raise ValueError("tau must be finite and positive")
    primary = [j for j in range(p) if j not in potential]
    if type(n) is not int or not m >= n >= len(primary):
        raise ValueError("n must satisfy m >= n >= number of primary columns")
    P, Q = F[:, primary], F[:, potential]
    if torch.linalg.matrix_rank(P) < len(primary):
        raise ValueError("primary columns must have full rank")
    residual = Q - P @ torch.linalg.lstsq(P, Q).solution
    span = residual.amax(0) - residual.amin(0)
    if (span <= 1e-10 * Q.abs().amax(0).clamp_min(1)).any():
        raise ValueError("potential column is in the span of the primary columns")
    scaled = F.clone()
    scaled[:, potential] = 2 * residual / span
    pseudo = F.new_zeros((len(potential), p))
    pseudo[torch.arange(len(potential)), potential] = 1 / tau
    augmented = torch.cat((scaled, pseudo))
    fixed = [] if fixed_ids is None else _fixed_pool(fixed_ids, m, n)[0].tolist()
    fixed += list(range(m, len(augmented)))
    W = scaled.T @ scaled / m
    # Whitening the I moment makes the existing A exchange exactly tr(A^-1 W).
    search = augmented if criterion == "D" else torch.linalg.solve_triangular(
        torch.linalg.cholesky(W), augmented.T, upper=False).T
    result = _exact_design(search, n + len(potential), "D" if criterion == "D" else "A",
                           fixed, restarts, generator, max_iter, max_elements, 64)
    ids = result["ids"][result["ids"] < m].sort().values
    X = scaled[ids]
    M = X.T @ X
    A = M + pseudo.T @ pseudo
    inverse = torch.linalg.inv(A)
    if criterion == "D":
        objective = torch.linalg.slogdet(A).logabsdet.item()
        gap = n * (scaled * (scaled @ inverse)).sum(1).max() - torch.trace(inverse @ M)
        floor = torch.exp(-gap.clamp_min(0) / p).item()
        result.update(d_efficiency_lower_bound=floor, efficiency_gap_bound=gap.item())
    else:
        objective = torch.trace(inverse @ W).item()
        H = inverse @ W @ inverse
        lower = objective - n * (scaled * (scaled @ H)).sum(1).max() + torch.trace(H @ M)
        floor = (lower.clamp_min(0) / objective).item()
    # Starts contain public real ids; restart scores retain the maximisation convention.
    result["starts"] = [[j for j in start if j < m] for start in result["starts"]]
    return dict(result, ids=ids, objective=objective, efficiency_lower_bound=floor,
                criterion=criterion, scaled_features=scaled)
