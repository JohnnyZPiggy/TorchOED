"""Chambolle–Pock solver and primal/dual certificates for D/A design (§240)."""
import torch


def _pdhg_step(F, criterion, w, w_bar, S, sigma, tau):
    eigenvalues, U = torch.linalg.eigh(S - sigma * (F.mT @ (w_bar[:, None] * F)))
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
    S_new = (U * dual) @ U.mT
    a = w + tau * ((F @ S_new) * F).sum(dim=-1)
    descending = a.sort(descending=True).values
    counts = torch.arange(1, len(a) + 1, dtype=a.dtype, device=a.device)
    # The largest prefix excess is the simplex threshold without a host index.
    threshold = ((descending.cumsum(0) - 1) / counts).max()
    w_new = (a - threshold).clamp_min(0)
    return w_new, 2 * w_new - w, S_new


def _pdhg_bounds(F, criterion, w, S, eye):
    M = F.mT @ (w[..., None] * F)
    L, info = torch.linalg.cholesky_ex(M)
    valid = info == 0
    L = torch.where(valid[..., None, None], L, eye)
    whitened = torch.linalg.solve_triangular(L, F.mT, upper=False)
    max_s = ((F @ S) * F).sum(dim=-1).amax(dim=-1)
    p = F.shape[1]
    if criterion == "D":
        value = 2 * L.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1)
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
    S = eye
    w_bar = w
    average_w, average_S = torch.zeros_like(w), torch.zeros_like(S)
    sigma = 1 / (1 + F.square().sum())
    tau = sigma / 4
    value, primal, dual = _pdhg_bounds(F, criterion, w, S, eye)
    best_w, best_value, best_bound = w, value, torch.maximum(primal, dual)
    for k in range(1, max_iter + 1):
        if bool(best_bound >= 1 - tol):
            break
        w, w_bar, S = _pdhg_step(F, criterion, w, w_bar, S, sigma, tau)
        average_w += (w - average_w) / k
        average_S += (S - average_S) / k
        designs = torch.stack((best_w, w, average_w))
        values, primal, dual = _pdhg_bounds(F, criterion, designs[1:], torch.stack((S, average_S)), eye)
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
