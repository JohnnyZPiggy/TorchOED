"""Certified support-restricted differentiation of D-optimal weights (§248)."""

import torch

from .approximate import approximate_design


def _spectral_bracket(gap, like):
    if gap == 0:
        return 1., 1.
    # Bisect in log x, evaluating x - 1 - log x with expm1 near x = 1.
    endpoints = []
    for sign in (-1., 1.):
        lo, hi = 0., gap + 2.
        for _ in range(64):
            mid = (lo + hi) / 2
            z = like.new_tensor(sign * mid)
            if float(z.expm1() - z) > gap:
                hi = mid
            else:
                lo = mid
        endpoints.append(float(like.new_tensor(sign * hi).exp()))
    return endpoints


def d_optimal_layer(F: torch.Tensor, *, tol: float = 1e-12, max_iter: int = 100_000
                    ) -> dict[str, torch.Tensor | bool | float]:
    """D-optimal weights and information, differentiated only when support is certified (§248).

    The certificate is evaluated in float64 up to rounding, without outward rounding.
    """
    if not isinstance(F, torch.Tensor) or F.dtype != torch.float64 or F.ndim != 2:
        raise ValueError("F must be a float64 matrix")
    m, p = F.shape
    if not 0 < p <= m:
        raise ValueError("F must have at least one column and at least as many rows as columns")

    with torch.no_grad():
        w = approximate_design(F.detach(), "D", tol=tol, max_iter=max_iter)["weights"]
        M = F.mT @ (w[:, None] * F)
        L = torch.linalg.cholesky(M)
        X = torch.linalg.solve_triangular(L, F.mT, upper=False).mT
        d = X.square().sum(1)
        gap = max(0., float(d.max()) - p)
        low, high = _spectral_bracket(gap, X)
        support = d >= low * p - 32 * p * torch.finfo(F.dtype).eps
        Xs = X[support]
        ws = w[support]
        size = ws.numel()
        diagonal, column = torch.triu_indices(p, p, device=F.device)
        scale = torch.where(diagonal == column, X.new_tensor(1.), X.new_tensor(2**.5))
        T = Xs[:, diagonal] * Xs[:, column] * scale
        singular = float(torch.linalg.svdvals(T)[-1]) if p <= size <= T.shape[1] else 0.
        off = X[~support]
        off_information = off.mT @ (w[~support, None] * off)
        radius = p**.5 * max(1 - low, high - 1) + float(off_information.norm())
        margin = singular * float(ws.min()) - radius if size else -radius
        certified = singular > 0 and margin > 0
        if certified:
            J = M.new_ones((size + 1, size + 1))
            J[:-1, :-1] = -(Xs @ Xs.mT).square()
            J[:-1, -1] = -1
            J[-1, -1] = 0

    if certified:
        attached = F.mT @ (w[:, None] * F)
        Fs = F[support]
        d_attached = (Fs.mT * torch.linalg.solve(attached, Fs.mT)).sum(0)
        residual = torch.cat((d_attached - p, (ws.sum() - 1).reshape(1)))
        correction = -torch.linalg.solve(J, residual)[:-1]
        w = w.masked_scatter(support, ws + (correction - correction.detach()))
        M = F.mT @ (w[:, None] * F)
    return dict(weights=w, information=M, support=support, certified=certified, gap=gap, margin=margin)
