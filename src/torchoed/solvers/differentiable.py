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

def _entropic_point(features, log_weights, tau):
    weights = log_weights.exp()
    chol = torch.linalg.cholesky(features.mT @ (weights[:, None] * features))
    whitened = torch.linalg.solve_triangular(chol, features.mT, upper=False).mT
    stationarity = whitened.square().sum(1) - tau * log_weights
    residual = (stationarity - weights @ stationarity).abs().max()
    logdet = 2 * chol.diagonal().log().sum()
    objective = logdet - tau * (weights @ log_weights)
    return weights, chol, whitened, stationarity, residual, logdet, objective


def _entropic_projected_solve(whitened, weights, tau, vector):
    left, right = torch.triu_indices(
        whitened.shape[1], whitened.shape[1], device=whitened.device)
    scale = torch.where(left == right, whitened.new_tensor(1.), whitened.new_tensor(2**.5))
    rows = whitened[:, left] * whitened[:, right] * scale
    weighted_rows = (weights / tau)[:, None] * rows
    reduced = rows.mT @ weighted_rows
    reduced.diagonal().add_(1)
    rhs = torch.stack((vector, torch.ones_like(vector)), dim=1)
    scaled = rhs - rows @ torch.linalg.solve(reduced, weighted_rows.mT @ rhs)
    weighted = weights @ scaled
    return (scaled[:, 0] - scaled[:, 1] * (weighted[0] / weighted[1])) / tau


class _EntropicDWeights(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, tau, tol, max_iter):
        m, p = features.shape
        log_weights = -features.new_full((m,), m).log()
        point = _entropic_point(features, log_weights, tau)
        steps = 0
        for _ in range(max_iter):
            weights, _, whitened, stationarity, residual, _, objective = point
            if float(residual) <= tol * p:
                break
            direction = _entropic_projected_solve(whitened, weights, tau, stationarity)
            step = 1.
            for _ in range(41):
                trial_log_weights = (log_weights + step * direction).log_softmax(0)
                try:
                    trial = _entropic_point(features, trial_log_weights, tau)
                except torch.linalg.LinAlgError:
                    # An aggressive trial can underflow enough weights to lose rank.
                    step *= .5
                    continue
                # Near the optimum the objective gain can round to zero.
                slack = 16 * torch.finfo(features.dtype).eps * objective.abs().clamp_min(1)
                if trial[-1] > objective or (
                    trial[-1] >= objective - slack and trial[4] < residual / 2
                ):
                    log_weights, point = trial_log_weights, trial
                    steps += 1
                    break
                step *= .5
            else:
                break
        weights, chol, whitened, _, residual, logdet, _ = point
        ctx.save_for_backward(features, weights, chol, whitened)
        ctx.tau = tau
        diagnostics = torch.stack((logdet, residual, features.new_tensor(steps)))
        ctx.mark_non_differentiable(diagnostics)
        return weights, diagnostics

    @staticmethod
    def backward(ctx, upstream, _diagnostics):
        features, weights, chol, whitened = ctx.saved_tensors
        adjoint = -weights * _entropic_projected_solve(whitened, weights, ctx.tau, upstream)
        inverse_rows = torch.linalg.solve_triangular(chol.mT, whitened.mT, upper=True).mT
        moment = inverse_rows.mT @ (adjoint[:, None] * inverse_rows)
        gradient = -2 * adjoint[:, None] * inverse_rows + 2 * weights[:, None] * (features @ moment)
        return gradient, None, None, None


def entropic_d_layer(F: torch.Tensor, tau: float, *, tol: float = 1e-12,
                     max_iter: int = 200) -> dict[str, torch.Tensor | float | int]:
    """Entropy-regularized D-optimal weights and information with an implicit adjoint (§249)."""
    if not isinstance(F, torch.Tensor) or F.dtype != torch.float64 or F.ndim != 2:
        raise ValueError("F must be a float64 matrix")
    m, p = F.shape
    if not 0 < p <= m:
        raise ValueError("F must have at least one column and at least as many rows as columns")
    if not tau > 0:
        raise ValueError("tau must be positive")
    weights, diagnostics = _EntropicDWeights.apply(F, tau, tol, max_iter)
    logdet, residual, iterations = diagnostics.tolist()
    information = F.mT @ (weights[:, None] * F)
    return dict(weights=weights, information=information, logdet=logdet, kkt_residual=residual,
                iterations=int(iterations), efficiency_bound=m ** (-tau / p))


def _linear_state(F, W, weights):
    M = F.mT @ (weights[:, None] * F)
    B = torch.cholesky_inverse(torch.linalg.cholesky(M))
    C = B @ W @ B
    return M, B, C, (W * B).sum(), ((F @ C) * F).sum(1)


def linear_optimal_layer(F: torch.Tensor, W: torch.Tensor | None = None, *,
                         tol: float = 1e-12, max_iter: int = 100_000
                         ) -> dict[str, torch.Tensor | bool | float]:
    """§252 certified A/I layer with float64 slack, without outward rounding."""
    if not isinstance(F, torch.Tensor) or F.ndim != 2 or F.dtype != torch.float64:
        raise ValueError("F must be a float64 matrix")
    m, p = F.shape
    if not 2 <= p <= m:
        raise ValueError("F must have m >= p >= 2")
    criterion = "A" if W is None else "I"
    if W is not None and (not isinstance(W, torch.Tensor) or W.shape != (p, p)
                          or W.dtype != F.dtype or W.device != F.device or not torch.allclose(W, W.mT)
                          or bool(torch.linalg.cholesky_ex(W).info)):
        raise ValueError("W must be positive definite symmetric float64 matching F")
    eye = torch.eye(p, dtype=F.dtype, device=F.device)
    moment = eye if W is None else W
    with torch.no_grad():
        w = approximate_design(F.detach(), criterion, B=None if W is None else W.detach(),
                               tol=tol, max_iter=max_iter)["weights"]
        w = w / w.sum()
        M, B, C, value, psi = _linear_state(F, moment, w)
        gap = (psi.max() - value).clamp_min(0)
        g = gap + 64*p*torch.finfo(F.dtype).eps*value
        norms = F.square().sum(1)
        moment_eigs = torch.linalg.eigvalsh(moment)
        a = moment_eigs[0]
        delta = (g*norms.max().pow(3)/a).sqrt()
        minimum = torch.linalg.eigvalsh(M)[0]
        optimum_minimum = torch.maximum(a/value, minimum-delta)
        beta, beta_star = minimum.reciprocal(), optimum_minimum.reciprocal()
        error = norms*moment_eigs[-1]*beta*beta_star*delta*(beta+beta_star)
        support = psi + error >= value - g
        rows, ws = F[support], w[support]
        i, j = torch.triu_indices(p, p, device=F.device)
        scale = torch.where(i == j, F.new_tensor(1.), F.new_tensor(2**.5))
        vectors = rows[:, i]*rows[:, j]*scale
        singular = float(torch.linalg.svdvals(vectors)[-1]) if 0 < len(rows) <= len(i) else 0.
        outside = F[~support]
        remainder = (outside.mT @ (w[~support, None]*outside)).norm()
        margin = float(ws.min()-(delta+remainder)/singular) if singular > 0 else -float("inf")
        certified = margin > 0
        if certified:
            H = 2 * (rows @ B @ rows.mT) * (rows @ C @ rows.mT)
            J = H.new_ones((len(rows)+1, len(rows)+1))
            J[:-1, :-1], J[-1, -1] = H, 0.
    if certified:
        _, _, _, value, psi = _linear_state(F, moment, w)
        # The projected derivative of phi - psi is the positive Hessian H.
        residual = torch.cat((value - psi[support], (ws.sum()-1).reshape(1)))
        correction = -torch.linalg.solve(J, residual)[:-1]
        w = w.masked_scatter(support, ws + (correction - correction.detach()))
    M, _, _, value, _ = _linear_state(F, moment, w)
    return dict(weights=w, information=M, support=support, certified=certified,
                gap=float(gap), margin=margin, value=value)
