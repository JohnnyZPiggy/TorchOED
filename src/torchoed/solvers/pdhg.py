"""Chambolle–Pock solver and primal/dual certificates for D/A design (§240)."""
import torch
from ..operators.projections import _project_simplex
from ..operators.spectral import _cholesky_logdet


_T0, _BETA, _DELTA, _MU = 1.0, 1.0, 0.99, 0.7


def _dual_prox(H, criterion, sigma):
    eigenvalues, U = torch.linalg.eigh(H)
    b = eigenvalues
    if criterion == "D":
        radical = (b.square() + 4 * sigma).sqrt()
        dual = torch.where(b >= 0, (b + radical) / 2, 2 * sigma / (radical - b))
    else:
        c = b / 3
        discriminant = (sigma / 2) ** 2 - c.pow(3)
        radical = discriminant.clamp_min(0).sqrt()
        u, v = sigma / 2 + radical, sigma / 2 - radical
        u = u.sign() * u.abs().pow(1 / 3)
        v = v.sign() * v.abs().pow(1 / 3)
        # Use the factorization of u³ + v³ to avoid cancellation when b < 0.
        cardano = torch.where(b < 0, sigma / (u.square() - u * v + v.square()), u + v)
        radius = c.clamp_min(0).sqrt()
        angle = ((sigma / 2) / radius.pow(3)).clamp(-1, 1).acos() / 3
        r = torch.where(discriminant >= 0, cardano, 2 * radius * angle.cos())
        r = r - (r.pow(3) - b * r - sigma) / (3 * r.square() - b)
        dual = r.square()
    return (U * dual) @ U.mT


def _pdhg_step(F, criterion, w, w_bar, S, sigma, tau):
    S_new = _dual_prox(S - sigma * (F.mT @ (w_bar[:, None] * F)), criterion, sigma)
    w_new = _project_simplex(w + tau * ((F @ S_new) * F).sum(dim=-1))
    return w_new, 2 * w_new - w, S_new


def _pdhg_linesearch_step(F, criterion, w, S, previous_t, previous_theta):
    S_new = _dual_prox(S - previous_t * (F.mT @ (w[:, None] * F)), criterion, previous_t)
    change = S_new - S
    t = previous_t * (1 + previous_theta) ** 0.5
    while True:
        theta = t / previous_t
        extrapolated = S_new + theta * change
        trial = _project_simplex(w + _BETA * t * ((F @ extrapolated) * F).sum(dim=-1))
        d = trial - w
        Kd = F.mT @ (d[:, None] * F)
        if bool(_BETA * t**2 * Kd.square().sum() <= _DELTA**2 * d.square().sum()):
            return trial, S_new, t, theta
        t *= _MU


def _pdhg_bounds(F, criterion, w, S, eye):
    M = F.mT @ (w[..., None] * F)
    L, info = torch.linalg.cholesky_ex(M)
    valid = info == 0
    L = torch.where(valid[..., None, None], L, eye)
    whitened = torch.linalg.solve_triangular(L, F.mT, upper=False)
    max_s = ((F @ S) * F).sum(dim=-1).amax(dim=-1)
    p = F.shape[1]
    if criterion == "D":
        value = _cholesky_logdet(L)
        primal = p / whitened.square().sum(dim=-2).amax(dim=-1)
        dual = ((torch.linalg.slogdet(S).logabsdet + value) / p).exp() * (p / max_s)
    else:
        inverse_L = torch.linalg.solve_triangular(L, eye, upper=False)
        trace = inverse_L.square().sum(dim=(-2, -1))
        inverse_F = inverse_L.mT @ whitened
        primal = trace / inverse_F.square().sum(dim=-2).amax(dim=-1)
        sqrt_trace = torch.linalg.eigvalsh(S).clamp_min(0).sqrt().sum(dim=-1)
        dual = sqrt_trace.square() / (max_s * trace)
        value = -trace
    return value, torch.where(valid, primal, 0), torch.where(valid, dual, 0)


def _pdhg_design(F, criterion, tol, max_iter, initial_weights):
    m, p = F.shape
    if initial_weights is None:
        w = F.new_full((m,), 1 / m)
    else:
        if (not isinstance(initial_weights, torch.Tensor) or initial_weights.dtype != F.dtype
                or initial_weights.device != F.device or initial_weights.shape != (m,)
                or not bool(torch.isfinite(initial_weights).all())
                or bool((initial_weights < 0).any()) or abs(float(initial_weights.sum()) - 1) > 1e-12):
            raise ValueError("initial_weights must match F and be a probability vector (m,)")
        w = initial_weights.clone()
    eye = torch.eye(p, dtype=F.dtype, device=F.device)
    chol, info = torch.linalg.cholesky_ex(F.mT @ (w[:, None] * F))
    if bool(info != 0):
        raise ValueError("PDHG requires positive-definite information at the initial design")
    S = torch.cholesky_inverse(chol)
    if criterion == "A":
        S = S @ S
    average_w = torch.zeros_like(w)
    t, theta, step_sum = _T0, 1.0, 0.0
    value, primal, dual = _pdhg_bounds(F, criterion, w, S, eye)
    best_w, best_value, best_bound = w, value, torch.maximum(primal, dual)
    for k in range(1, max_iter + 1):
        if bool(best_bound >= 1 - tol):
            break
        w, S, t, theta = _pdhg_linesearch_step(F, criterion, w, S, t, theta)
        step_sum += t
        average_w += (t / step_sum) * (w - average_w)
        designs = torch.stack((best_w, w, average_w))
        # Keep the Cholesky solve unbatched: broadcasting the tall RHS on CUDA
        # produced unequal bounds even for identical current and average weights.
        current = _pdhg_bounds(F, criterion, w, S, eye)
        averaged = _pdhg_bounds(F, criterion, average_w, S, eye)
        values, primal, dual = (torch.stack(pair) for pair in zip(current, averaged))
        candidates = torch.cat((best_bound[None], torch.maximum(primal, dual)))
        best_bound, index = candidates.max(dim=0)
        # Gather a scalar index on-device, including on CUDA.
        best_w = torch.gather(designs, 0, index.expand(1, m)).squeeze(0)
        best_value = torch.gather(torch.cat((best_value[None], values)), 0, index[None]).squeeze(0)
    else:
        k = max_iter + 1
    if not bool(best_bound > 0):
        raise ValueError("PDHG did not reach positive-definite information")
    return dict(weights=best_w, value=best_value, efficiency_bound=float(best_bound), iterations=k - 1)
