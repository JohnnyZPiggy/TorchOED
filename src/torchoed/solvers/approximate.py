"""Finite-candidate approximate design solvers (P3 gate §149–§152, P5 gate §172)."""
import torch

from ..certificates.rounding import efficient_rounding as efficient_rounding
from ..certificates.screening import screen_d, screen_kiefer
from ..operators.low_rank import _d_rank_update
from .frank_wolfe import _away_float32, _exact_step as _exact_step, _frank_wolfe_design
from .multiplicative import (
    _mirror_design,
    _multiplicative_design,
    _multiplicative_float32,
    _multiplicative_float32_a,
)
from .pdhg import _pdhg_design


def approximate_design(F: torch.Tensor, criterion: str = "D", *,
                       B: torch.Tensor | None = None, tol: float = 1e-9,
                       max_iter: int = 100_000,
                       initial_weights: torch.Tensor | None = None,
                       prior_batch_size: int = 32,
                       method: str = "pairwise",
                       screen_every: int = 0, gram: str = "float64") -> dict[str, torch.Tensor | float | int]:
    """Return weights, public criterion value, efficiency bound and iterations.

    Uses P3_GATE §150 pairwise Frank–Wolfe and exact line searches. At
    max_iter the current design and its certificate are returned as-is.
    3D F(N,m,p) uses common weights and mean scenario criteria (§158–§159);
    its certificate concerns only the supplied finite scenarios.
    method="away" uses docs/P5_GATE.md section 172 exact away/toward steps (2D only).
    method="multiplicative" uses docs/P5_GATE.md §174 monotone updates (2D only;
    uniform start unless initial_weights is given, zeros stay zero, no iteration
    bound is proved, may need many iterations, returns as-is at max_iter).
    gram="float32" selects float32 search (§246, §253, §276), float64 finish and certificate for multiplicative D/A or away D.
    method="mirror" uses docs/P5_GATE.md §220 Burg mirror descent for 2D D/A
    (O(log t / t) rate for boundary optima; may need many iterations).
    method="pdhg" uses docs/P5_GATE.md §241 PDHG with Malitsky–Pock linesearch for 2D D/A (no step-size tuning; certificates §241 (c)).
    screen_every >= 1 permanently removes §189 (a) (D) or §190 q=-1 (A) safe-screened
    rows during multiplicative, away or mirror steps, doubling the interval after a pass that
    removes no row and resetting to screen_every when rows are removed; the full optimum
    and full-set efficiency bound are preserved.
    """
    if (not isinstance(F, torch.Tensor) or F.dtype != torch.float64
            or F.ndim not in (2, 3) or F.shape[-1] < 2 or F.shape[-2] < F.shape[-1]
            or (F.ndim == 2 and not bool(torch.isfinite(F).all()))):
        raise ValueError("F must be finite float64 (m,p), m >= p >= 2")
    if criterion not in ("D", "A", "I") or not 0 <= tol < 1:
        raise ValueError("criterion must be D/A/I and 0 <= tol < 1")
    if type(max_iter) is not int or max_iter < 0:
        raise ValueError("max_iter must be a nonnegative integer")
    if type(screen_every) is not int or screen_every < 0:
        raise ValueError("screen_every must be a nonnegative integer")
    if method not in ("pairwise", "away", "multiplicative", "mirror", "pdhg") or (method != "pairwise" and F.ndim == 3):
        raise ValueError("method must be pairwise, or away/multiplicative/mirror/pdhg with 2D F")
    if method in ("mirror", "pdhg") and (criterion not in ("D", "A") or B is not None):
        raise ValueError(f"method={method!r} requires criterion in ('D', 'A') and B is None")
    if screen_every > 0 and (criterion not in ("D", "A") or method not in ("multiplicative", "away", "mirror") or F.ndim != 2 or B is not None):
        raise ValueError("screen_every >= 1 requires criterion in ('D', 'A'), method in ('multiplicative', 'away', 'mirror'), 2D F and B is None")
    if gram not in ("float64", "float32"):
        raise ValueError("gram must be 'float64' or 'float32'")
    if gram == "float32":
        if (F.ndim != 2 or B is not None or screen_every
                or not ((criterion == "D" and method in ("multiplicative", "away"))
                        or (criterion == "A" and method == "multiplicative"))):
            raise ValueError("float32 Gram requires multiplicative or away D, or multiplicative A, 2D F, B is None and no screening")
        if method == "multiplicative" and criterion == "D":
            weights, used = _multiplicative_float32(F, tol, max_iter, initial_weights)
            result = _multiplicative_design(F, "D", None, tol, max_iter - used, weights, 0)
        elif method == "multiplicative":
            weights, used = _multiplicative_float32_a(F, tol, max_iter, initial_weights)
            result = _multiplicative_design(F, "A", None, tol, max_iter - used, weights, 0)
        else:
            weights, used = _away_float32(F, tol, max_iter, initial_weights)
            result = _frank_wolfe_design(
                F, "D", None, tol, max_iter - used, weights, "away", 0, F.shape[1],
                screen_d, screen_kiefer, _d_rank_update,
            )
        result["iterations"] += used
        return result
    if F.ndim == 3:
        return _prior_design(F, criterion, B, tol, max_iter, initial_weights, prior_batch_size)
    if method == "multiplicative":
        return _multiplicative_design(F, criterion, B, tol, max_iter, initial_weights, screen_every)
    if method == "mirror":
        return _mirror_design(F, criterion, tol, max_iter, initial_weights, screen_every)
    if method == "pdhg":
        return _pdhg_design(F, criterion, tol, max_iter, initial_weights)
    p = F.shape[1]
    return _frank_wolfe_design(
        F, criterion, B, tol, max_iter, initial_weights, method, screen_every, p,
        screen_d, screen_kiefer, _d_rank_update,
    )


def _prior_design(F, criterion, B, tol, max_iter, initial_weights, batch_size):
    N, m, p = F.shape
    if N == 0 or type(batch_size) is not int or batch_size < 1:
        raise ValueError("3D F needs scenarios and a positive integer prior_batch_size")
    if any(not bool(torch.isfinite(chunk).all()) for chunk in F.split(batch_size)):
        raise ValueError("F must be finite float64 (N,m,p)")
    if criterion == "I":
        if (B is None or B.dtype != F.dtype or B.device != F.device
                or B.shape != (N, p, p) or not torch.allclose(B, B.mT)):
            raise ValueError("3D I requires symmetric float64 B(N,p,p) matching F")
        torch.linalg.cholesky(B)
    elif B is not None:
        raise ValueError("B is only used for I")
    if initial_weights is None:
        w = F.new_full((m,), 1 / m)
    else:
        if (not isinstance(initial_weights, torch.Tensor) or initial_weights.dtype != F.dtype
                or initial_weights.device != F.device or initial_weights.shape != (m,)
                or not bool(torch.isfinite(initial_weights).all()) or bool((initial_weights < 0).any())
                or abs(float(initial_weights.sum()) - 1) > 1e-12):
            raise ValueError("initial_weights must match F and be a probability vector (m,)")
        w = initial_weights.clone()
    if N == 1:
        return approximate_design(F[0], criterion, B=B[0] if B is not None else None,
                                  tol=tol, max_iter=max_iter, initial_weights=w)
    moments = B if B is not None else torch.eye(p, dtype=F.dtype, device=F.device).expand(N, p, p)
    for iteration in range(max_iter + 1):
        sensitivity, total = F.new_zeros(m), F.new_zeros(())
        inverses, matrices = [], []
        for start in range(0, N, batch_size):
            X, C = F[start:start + batch_size], moments[start:start + batch_size]
            M = X.mT @ (w[None, :, None] * X)
            L = torch.linalg.cholesky(M)
            H = torch.cholesky_inverse(L)
            if criterion == "D":
                W = torch.linalg.solve_triangular(L.mT, X, upper=True, left=False)
                sensitivity += W.square().sum(-1).sum(0)
                total += 2 * L.diagonal(dim1=-2, dim2=-1).log().sum()
            else:
                R = X @ H
                sensitivity += (R * (R @ C)).sum(-1).sum(0)
                total += (C * H).sum()
            inverses.append(H); matrices.append(M)
        sensitivity, total = sensitivity / N, total / N
        tau = F.new_tensor(p) if criterion == "D" else total
        beta = float(tau / sensitivity.max())
        if beta >= 1 - tol or iteration == max_iter:
            return dict(weights=w, value=total if criterion == "D" else -total,
                        efficiency_bound=beta, iterations=iteration)
        support = (w > 0).nonzero().flatten()
        a, b = torch.stack((sensitivity.argmax(), support[sensitivity[support].argmin()])).tolist()
        H, M = torch.cat(inverses), torch.cat(matrices)
        fa, fb = F[:, a], F[:, b]
        va, vb = (H @ fa[..., None]).squeeze(-1), (H @ fb[..., None]).squeeze(-1)
        da, db, c = (fa * va).sum(-1), (fb * vb).sum(-1), (fa * vb).sum(-1)
        e, h = da - db, (da * db - c.square()).clamp_min(0)
        if criterion != "D":
            Ba, Bb = (moments @ va[..., None]).squeeze(-1), (moments @ vb[..., None]).squeeze(-1)
            sa, sb, z = (va * Ba).sum(-1), (vb * Bb).sum(-1), (va * Bb).sum(-1)
            q, r = sb - sa, sa * db + sb * da - 2 * c * z

        def derivative(alpha):
            t = 1 + e * alpha - h * alpha**2
            if bool((t <= 0).any()):
                return -float("inf")
            return float(((e - 2*h*alpha)/t).mean() if criterion == "D" else
                         -((q + 2*r*alpha + (q*h + r*e)*alpha**2)/t.square()).mean())

        lo, hi = 0., float(w[b])
        endpoint = M + hi * (fa[..., None] * fa[:, None, :] - fb[..., None] * fb[:, None, :])
        _, info = torch.linalg.cholesky_ex(endpoint)
        if bool((info == 0).all()) and derivative(hi) >= 0:
            lo = hi
        else:
            for _ in range(53):
                mid = (lo + hi) / 2
                if derivative(mid) > 0:
                    lo = mid
                else:
                    hi = mid
        w[a] += lo
        w[b] -= lo
