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
    At a degenerate optimum (non-unique weights, or a candidate with d_i = p and zero weight)
    `certified` is False and the outputs carry no gradient; in general no directional derivative exists there (§275 (a)).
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
        # rounding in d can hide a gap of this size; without it an exact zero certifies any weight
        low, high = _spectral_bracket(gap + 64 * p * torch.finfo(F.dtype).eps, X)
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


def _entropic_gram_mv(whitened, weights, tau, v):
    x = whitened.mT @ (v[:, None] * whitened)
    u = ((whitened @ x) * whitened).sum(1)
    return torch.where(v != 0, tau * (v / weights), v.new_zeros(())) + u


def _entropic_cg_solve(features, weights, whitened, inverse_rows, tau, upstream,
                       *, tol=None, max_iter=None):
    p = whitened.shape[1]
    cap = 10 * (p * (p + 1) // 2 + 1) if max_iter is None else max_iter
    inv_d = weights / tau
    mu = tau / weights.max()
    b_sq = inverse_rows.square().sum(1)
    grad_factor = 2 * (b_sq.max().sqrt() + (weights[:, None] * features).norm() * b_sq.norm())

    ones = torch.ones_like(upstream)
    y, s = torch.zeros_like(upstream), torch.zeros_like(upstream)
    ry, rs = upstream.clone(), ones.clone()
    zy, zs = inv_d * ry, inv_d * rs
    py, ps = zy.clone(), zs.clone()
    rzy, rzs = ry @ zy, rs @ zs

    def _eval():
        alpha = y.sum() / s.sum()
        v = y - alpha * s
        gy = _entropic_gram_mv(whitened, weights, tau, y)
        gs = _entropic_gram_mv(whitened, weights, tau, s)
        r = (upstream - gy) - alpha * (ones - gs)
        c = v.mean()
        e = torch.hypot(v.numel() ** 0.5 * c, (r - r.mean()).norm() / mu)
        return -v, float(e), float(e * grad_factor)

    iters = 0
    for it in range(1, cap + 1):
        iters = it
        if float(rzy) > 0:
            ap = _entropic_gram_mv(whitened, weights, tau, py)
            denom = py @ ap
            if float(denom) > 0:
                step = rzy / denom
                y = y + step * py
                ry = ry - step * ap
                zy = inv_d * ry
                new_rz = ry @ zy
                py = zy + (new_rz / rzy) * py
                rzy = new_rz
            else:
                rzy = rzy.new_zeros(())
        if float(rzs) > 0:
            ap = _entropic_gram_mv(whitened, weights, tau, ps)
            denom = ps @ ap
            if float(denom) > 0:
                step = rzs / denom
                s = s + step * ps
                rs = rs - step * ap
                zs = inv_d * rs
                new_rz = rs @ zs
                ps = zs + (new_rz / rzs) * ps
                rzs = new_rz
            else:
                rzs = rzs.new_zeros(())
        if tol is not None and (it % 5 == 0 or (float(rzy) <= 0 and float(rzs) <= 0)):
            lam, e, e_grad = _eval()
            if e_grad <= tol:
                return lam, e, e_grad, iters
    lam, e, e_grad = _eval()
    if tol is not None and e_grad > tol:
        raise RuntimeError("CG adjoint did not reach adjoint_tol")
    return lam, e, e_grad, iters


class _EntropicDWeights(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, tau, tol, max_iter, adjoint, adjoint_tol):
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
        ctx.adjoint = adjoint
        ctx.adjoint_tol = adjoint_tol
        diagnostics = torch.stack((logdet, residual, features.new_tensor(steps)))
        ctx.mark_non_differentiable(diagnostics)
        return weights, diagnostics

    @staticmethod
    def backward(ctx, upstream, _diagnostics):
        features, weights, chol, whitened = ctx.saved_tensors
        inverse_rows = torch.linalg.solve_triangular(chol.mT, whitened.mT, upper=True).mT
        if ctx.adjoint == "cg":
            adjoint, _, _, _ = _entropic_cg_solve(
                features, weights, whitened, inverse_rows, ctx.tau, upstream, tol=ctx.adjoint_tol
            )
        else:
            adjoint = -weights * _entropic_projected_solve(whitened, weights, ctx.tau, upstream)
        moment = inverse_rows.mT @ (adjoint[:, None] * inverse_rows)
        gradient = -2 * adjoint[:, None] * inverse_rows + 2 * weights[:, None] * (features @ moment)
        return gradient, None, None, None, None, None


def entropic_d_layer(F: torch.Tensor, tau: float, *, tol: float = 1e-12,
                     max_iter: int = 200, adjoint: str = "woodbury",
                     adjoint_tol: float = 1e-10) -> dict[str, torch.Tensor | float | int]:
    """Entropy-regularized D-optimal weights and information with Woodbury (§249) or CG (§251) adjoint."""
    if not isinstance(F, torch.Tensor) or F.dtype != torch.float64 or F.ndim != 2:
        raise ValueError("F must be a float64 matrix")
    m, p = F.shape
    if not 0 < p <= m:
        raise ValueError("F must have at least one column and at least as many rows as columns")
    if not tau > 0:
        raise ValueError("tau must be positive")
    if adjoint not in ("woodbury", "cg"):
        raise ValueError("adjoint must be 'woodbury' or 'cg'")
    if not adjoint_tol > 0:
        raise ValueError("adjoint_tol must be positive")
    weights, diagnostics = _EntropicDWeights.apply(F, tau, tol, max_iter, adjoint, adjoint_tol)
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


def _entropic_linear_point(features, moment, log_weights, tau):
    weights = log_weights.exp()
    chol = torch.linalg.cholesky(features.mT @ (weights[:, None] * features))
    whitened = torch.linalg.solve_triangular(chol, features.mT, upper=False).mT
    half = torch.linalg.solve_triangular(chol, moment, upper=False)
    K = torch.linalg.solve_triangular(chol, half.mT, upper=False).mT
    evals, eigvecs = torch.linalg.eigh(0.5 * (K + K.mT))
    rotated = whitened @ eigvecs
    stationarity = (rotated.square() * evals).sum(1) - tau * log_weights
    residual = (stationarity - weights @ stationarity).abs().max()
    phi = evals.sum()
    return weights, chol, rotated, evals, stationarity, residual, phi, phi + tau * (weights @ log_weights)


def _entropic_linear_projected_solve(rotated, evals, weights, tau, vector):
    left, right = torch.triu_indices(rotated.shape[1], rotated.shape[1], device=rotated.device)
    scale = torch.where(left == right, rotated.new_tensor(1.), rotated.new_tensor(2**.5))
    rows = rotated[:, left] * rotated[:, right] * (scale * (evals[left] + evals[right]).clamp_min(0.).sqrt())
    weighted_rows = (weights / tau)[:, None] * rows
    reduced = rows.mT @ weighted_rows
    reduced.diagonal().add_(1.)
    rhs = torch.stack((vector, torch.ones_like(vector)), dim=1)
    scaled = rhs - rows @ torch.linalg.solve(reduced, weighted_rows.mT @ rhs)
    weighted = weights @ scaled
    return (scaled[:, 0] - scaled[:, 1] * (weighted[0] / weighted[1])) / tau


class _EntropicLinearWeights(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, moment, tau, tol, max_iter, has_w):
        m, p = features.shape
        log_weights = -features.new_full((m,), m).log()
        point = _entropic_linear_point(features, moment, log_weights, tau)
        steps = 0
        for _ in range(max_iter):
            weights, _, rotated, evals, stationarity, residual, _, objective = point
            if float(residual) <= tol * p:
                break
            log_dir = _entropic_linear_projected_solve(rotated, evals, weights, tau, stationarity)
            slope = -(stationarity @ (weights * log_dir))
            step = 1.
            for _ in range(41):
                trial_log = (log_weights + step * log_dir).log_softmax(0)
                try:
                    trial = _entropic_linear_point(features, moment, trial_log, tau)
                except torch.linalg.LinAlgError:
                    step *= .5
                    continue
                slack = 16 * torch.finfo(features.dtype).eps * objective.abs().clamp_min(1)
                if trial[-1] <= objective + 1e-4 * step * slope or (
                    trial[-1] <= objective + slack and trial[5] < residual / 2
                ):
                    log_weights, point = trial_log, trial
                    steps += 1
                    break
                step *= .5
            else:
                break
        weights, chol, rotated, evals, _, residual, phi, _ = point
        ctx.save_for_backward(features, moment, weights, chol, rotated, evals)
        ctx.tau, ctx.has_w = tau, has_w
        diagnostics = torch.stack((phi, residual, features.new_tensor(steps)))
        ctx.mark_non_differentiable(diagnostics)
        return weights, diagnostics

    @staticmethod
    def backward(ctx, upstream, _diagnostics):
        features, moment, weights, chol, rotated, evals = ctx.saved_tensors
        adjoint = weights * _entropic_linear_projected_solve(rotated, evals, weights, ctx.tau, upstream)
        B = torch.cholesky_inverse(chol)
        C = B @ moment @ B
        BRa = B @ (features.mT @ (adjoint[:, None] * features))
        grad_F = 2 * adjoint[:, None] * (features @ C) - 2 * weights[:, None] * (features @ (C @ BRa.mT + BRa @ C))
        return grad_F, (BRa @ B if ctx.has_w else None), None, None, None, None


def entropic_linear_layer(F: torch.Tensor, tau: float, W: torch.Tensor | None = None, *,
                          tol: float = 1e-12, max_iter: int = 200) -> dict[str, torch.Tensor | float | int]:
    """Entropy-regularized A/I-optimal weights and information with Woodbury adjoint (§255).

    Small ``tau`` can cause float64 weight underflow (§255 (e)); weights are never clipped silently.
    """
    if not isinstance(F, torch.Tensor) or F.dtype != torch.float64 or F.ndim != 2:
        raise ValueError("F must be a float64 matrix")
    m, p = F.shape
    if not 0 < p <= m:
        raise ValueError("F must have at least one column and at least as many rows as columns")
    if not tau > 0:
        raise ValueError("tau must be positive")
    if W is not None and (not isinstance(W, torch.Tensor) or W.dtype != torch.float64 or W.shape != (p, p)):
        raise ValueError("W must be a float64 (p, p) matrix")
    moment = torch.eye(p, dtype=F.dtype, device=F.device) if W is None else W
    weights, diagnostics = _EntropicLinearWeights.apply(F, moment, tau, tol, max_iter, W is not None)
    value, residual, iterations = diagnostics.tolist()
    information = F.mT @ (weights[:, None] * F)
    bound = max(0.0, 1.0 - tau * float(F.new_tensor(m).log()) / value)
    return dict(weights=weights, information=information, value=value, kkt_residual=residual,
                iterations=int(iterations), efficiency_bound=bound)


def d_optimal_directional(F: torch.Tensor, dF: torch.Tensor, *, tol: float = 1e-12,
                          max_iter: int = 100_000, active_tol: float = 1e-6
                          ) -> dict[str, torch.Tensor | list[int] | float]:
    """One-sided directional derivative of D-optimal weights and information along dF (§278).

    Conditional on ``active_tol`` (§278 (d)); carries no certificate; one-sided, so the
    derivative along ``-dF`` requires a separate call.
    """
    m, p = F.shape
    with torch.no_grad():
        w = approximate_design(F.detach(), "D", tol=tol, max_iter=max_iter)["weights"]
        M = F.mT @ (w[:, None] * F)
        R = torch.linalg.inv(M)
        d = ((F @ R) * F).sum(1)
        S0 = d >= p * (1.0 - active_tol)
        Fs, Gs, ws = F[S0], dF[S0], w[S0]
        k, free = Fs.shape[0], ws > active_tol
        H = (Fs @ R @ Fs.mT).square()
        eig = torch.linalg.eigvalsh(H) if k else F.new_zeros(1)
        min_eig, max_eig = float(eig[0].item()), float(eig[-1].item())
        if k == 0 or min_eig <= 1e-10 * max_eig:
            raise ValueError("active information matrices are linearly dependent (§275 (a))")
        B = Gs.mT @ (ws[:, None] * Fs)
        B = B + B.mT
        b = 2.0 * ((Gs @ R) * Fs).sum(1) - ((Fs @ (R @ B @ R)) * Fs).sum(1)
        J, u = free.clone(), F.new_zeros(k)
        b_scale = max(1.0, float(b.abs().max().item()))
        for _ in range(4 * k + 20):
            idx = torch.nonzero(J, as_tuple=False).flatten()
            s = idx.numel()
            K_mat = F.new_ones((s + 1, s + 1))
            K_mat[:s, :s], K_mat[s, s] = H[idx[:, None], idx], 0.0
            sol = torch.linalg.solve(K_mat, torch.cat((b[idx], F.new_zeros(1))))
            v, eta = F.new_zeros(k), float(sol[s].item())
            v[idx] = sol[:s]
            bad = J & (~free) & (v < -1e-14)
            if bool(bad.any()):
                bi = torch.nonzero(bad, as_tuple=False).flatten()
                alphas = u[bi] / (u[bi] - v[bi])
                pos = int(torch.argmin(alphas).item())
                u = u + float(alphas[pos].item()) * (v - u)
                u[bi[pos]] = 0.0
                J[bi[pos]] = False
                continue
            u = torch.where(free, v, v.clamp_min(0.0))
            rg, cand = b - H @ u - eta, (~J) & (~free)
            if bool(cand.any()):
                ci = torch.nonzero(cand, as_tuple=False).flatten()
                pos = int(torch.argmax(rg[ci]).item())
                if float(rg[ci[pos]].item()) > 1e-12 * b_scale:
                    J[ci[pos]] = True
                    continue
            break
        dweights = F.new_zeros(m)
        dweights[S0] = u
        dinformation = B + Fs.mT @ (u[:, None] * Fs)
        entering = [int(i) for i in torch.nonzero(S0, as_tuple=False).flatten()[(~free) & (u > 1e-12)].tolist()]
    return dict(dweights=dweights, dinformation=dinformation, weights=w, information=M,
                active=S0, entering=entering, min_eigenvalue=min_eig)
