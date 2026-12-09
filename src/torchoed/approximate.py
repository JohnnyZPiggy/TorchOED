"""Finite-candidate pairwise weight exchange with equivalence certificates."""
import torch

from .criteria import a_optimality, d_optimality, i_optimality
from .information import weighted_information


def efficient_rounding(w: torch.Tensor, n: int) -> dict[str, torch.Tensor | float]:
    """Round weights by §151; epsilon times the input certificate bounds efficiency."""
    if (not isinstance(w, torch.Tensor) or w.dtype != torch.float64 or w.ndim != 1
            or not bool(torch.isfinite(w).all()) or bool((w < 0).any())):
        raise ValueError("w must be finite nonnegative float64 (m,)")
    support = (w > 0).nonzero().flatten()
    if type(n) is not int or n < len(support) or not len(support):
        raise ValueError("n must be an integer >= the nonempty support size")
    weights = w[support]
    c = ((n - len(support) / 2) * weights).ceil().long()
    for _ in range(max(0, n - int(c.sum()))):
        c[(c / weights).argmin()] += 1
    for _ in range(max(0, int(c.sum()) - n)):
        c[((c - 1) / weights).argmax()] -= 1
    counts = torch.zeros_like(w, dtype=torch.int64)
    counts[support] = c
    return dict(counts=counts, ids=torch.repeat_interleave(
        torch.arange(len(w), device=w.device), counts), epsilon=float((c / (n * weights)).min()))


def _d_rank_update(F, H, d, a, b, alpha):
    for u, step in ((F[a], alpha), (F[b], -alpha)):
        v = H @ u
        delta = 1 + step * (u @ v)
        if delta < 1e-8:
            return None, d
        d = d - (step / delta) * (F @ v).square()
        H = H - (step / delta) * torch.outer(v, v)
    return H, d


def _d_away_update(F, H, d, k, t):
    a, q = 1-t, 1+(d[k]-1)*t
    u = H @ F[k]
    g = F @ u
    return (H-(t/q)*torch.outer(u, u))/a, (d-(t/q)*g.square())/a


def _ai_away_update(F, B, state, k, t):
    H, R, s, tau = state
    u = H @ F[k]
    a, q = 1-t, 1+(F[k]@u-1)*t
    c = t/q
    g, b, gamma = R@F[k], R@(B@u), u@(B@u)
    return ((H-c*torch.outer(u, u))/a, (R-c*torch.outer(g, u))/a,
            (s-2*c*g*b+c*c*gamma*g.square())/a**2, (tau-c*gamma)/a)


def _ai_rank_update(F, B, state, receiver, donor, alpha):
    H, R, s, tau = state
    for u, delta in ((F[receiver], alpha), (F[donor], -alpha)):
        v = H @ u
        rho = 1 + delta * (u @ v)
        if rho < 1e-8:
            return None, R, s, tau
        k = delta / rho
        a, b, gamma = R @ u, R @ (B @ v), v @ B @ v
        H, R = H - k * torch.outer(v, v), R - k * torch.outer(a, v)
        s, tau = s - 2*k*a*b + k*k*gamma*a.square(), tau - k*gamma
    return H, R, s, tau


def _exact_step(criterion: str, d: float, h: float, C: float, p: int, lo: float, hi: float) -> float:
    if d <= 1:
        return lo
    if criterion == "D":
        t = (d-p)/(p*(d-1))
    else:
        V, U = h/d, max(0., C-h/d)
        if V == 0:
            return lo
        if U == 0:
            return hi
        R = (U/(V*(d-1)))**0.5
        t = (1-R)/(1+R*(d-1))
    return min(hi, max(lo, t))


def approximate_design(F: torch.Tensor, criterion: str = "D", *,
                       B: torch.Tensor | None = None, tol: float = 1e-9,
                       max_iter: int = 100_000,
                       initial_weights: torch.Tensor | None = None,
                       prior_batch_size: int = 32,
                       method: str = "pairwise") -> dict[str, torch.Tensor | float | int]:
    """Return weights, public criterion value, efficiency bound and iterations.

    Uses P3_GATE §150 pairwise Frank–Wolfe and exact line searches. At
    max_iter the current design and its certificate are returned as-is.
    3D F(N,m,p) uses common weights and mean scenario criteria (§158–§159);
    its certificate concerns only the supplied finite scenarios.
    method="away" uses docs/P5_GATE.md section 172 exact away/toward steps (2D only).
    method="multiplicative" uses docs/P5_GATE.md §174 monotone updates (2D only;
    uniform start unless initial_weights is given, zeros stay zero, no iteration
    bound is proved, may need many iterations, returns as-is at max_iter).
    """
    if (not isinstance(F, torch.Tensor) or F.dtype != torch.float64
            or F.ndim not in (2, 3) or F.shape[-1] < 2 or F.shape[-2] < F.shape[-1]
            or (F.ndim == 2 and not bool(torch.isfinite(F).all()))):
        raise ValueError("F must be finite float64 (m,p), m >= p >= 2")
    if criterion not in ("D", "A", "I") or not 0 <= tol < 1:
        raise ValueError("criterion must be D/A/I and 0 <= tol < 1")
    if type(max_iter) is not int or max_iter < 0:
        raise ValueError("max_iter must be a nonnegative integer")
    if method not in ("pairwise", "away", "multiplicative") or (method != "pairwise" and F.ndim == 3):
        raise ValueError("method must be pairwise, or away/multiplicative with 2D F")
    if F.ndim == 3:
        return _prior_design(F, criterion, B, tol, max_iter, initial_weights, prior_batch_size)
    if method == "multiplicative":
        return _multiplicative_design(F, criterion, B, tol, max_iter, initial_weights)
    p = F.shape[1]
    if criterion == "I":
        if (B is None or B.dtype != F.dtype or B.device != F.device
                or B.shape != (p, p) or not torch.allclose(B, B.mT)):
            raise ValueError("I requires symmetric float64 B matching F")
        C = torch.linalg.cholesky(B)
    else:
        if B is not None:
            raise ValueError("B is only used for I")
        C = torch.eye(p, dtype=F.dtype, device=F.device)
    if initial_weights is None:
        R = F.clone()
        w = F.new_zeros(F.shape[0])
        initial = R.square().sum(1).max()
        for _ in range(p):
            norms = R.square().sum(1)
            i = norms.argmax()
            if bool(norms[i] <= 1e-12 * initial):
                raise ValueError("F is numerically rank deficient")
            q = R[i] / norms[i].sqrt()
            R = R - (R @ q)[:, None] * q
            w[i] = 1 / p
    else:
        if (not isinstance(initial_weights, torch.Tensor) or initial_weights.dtype != F.dtype
                or initial_weights.device != F.device or initial_weights.shape != (len(F),)
                or not bool(torch.isfinite(initial_weights).all())
                or bool((initial_weights < 0).any()) or abs(float(initial_weights.sum()) - 1) > 1e-12):
            raise ValueError("initial_weights must match F and be finite nonnegative float64 (m,) summing to 1")
        initial_weights = initial_weights.clone()
        w = initial_weights.clone()
    iteration = 0
    H = None
    rank_updates = criterion == "D"
    ai_away = criterion in ("A", "I") and method == "away"
    ai_updates = (criterion in ("A", "I") and F.device.type == "cuda" and method == "pairwise") or ai_away
    while True:
        support = (w > 0).nonzero().flatten()
        if iteration == 0:
            initial_support = support
        refresh = (not rank_updates and not ai_updates) or H is None or iteration % 50 == 0
        if refresh:
            X = F[support]
            M = X.mT @ (w[support, None] * X)
            L = torch.linalg.cholesky(M)
            W = torch.linalg.solve_triangular(L.mT, F, upper=True, left=False)
            d = W.square().sum(1)
            if rank_updates or ai_updates:
                H = torch.cholesky_inverse(L)
        if criterion == "D":
            s, tau = d, F.new_tensor(p)
        elif not ai_updates or refresh:
            V = torch.linalg.solve_triangular(L, C, upper=False)
            Gt = W @ V
            s, tau = Gt.square().sum(1), V.square().sum()
            if ai_updates:
                R = F @ H
        beta = float(tau / s.max())
        if rank_updates and beta < 1 - tol and iteration < max_iter:
            gap = 64 * torch.finfo(F.dtype).eps * s.abs().max()
            if (s >= s.max() - gap).sum() > 1:
                # Replay ambiguous problems from initialization with original arithmetic.
                rank_updates = False
                if initial_weights is None:
                    w.zero_()
                    w[initial_support] = 1 / p
                else:
                    w.copy_(initial_weights)
                H = None
                continue
        if (criterion == "D" or ai_away) and not refresh:
            # Resolve competing candidates using the original Cholesky arithmetic.
            gap = 64 * torch.finfo(F.dtype).eps * s.abs().max()
            if ((s >= s.max() - gap).sum() > 1 or
                    (s[support] <= s[support].min() + gap).sum() > 1):
                H = None
                continue
        if beta >= 1 - tol or iteration == max_iter:
            if not refresh:
                # Only a fresh Cholesky evaluation may certify termination.
                H = None
                continue
            value = (d_optimality(M) if criterion == "D" else
                     a_optimality(M) if criterion == "A" else i_optimality(M, B))
            return dict(weights=w, value=value, efficiency_bound=beta, iterations=iteration)
        a, b = torch.stack((s.argmax(), support[s[support].argmin()])).tolist()
        if method == "away":
            away = len(support) > 1 and bool(tau-s[b] > s[a]-tau)
            k = b if away else a
            lo = -float(w[k]/(1-w[k])) if away else 0.
            hi = 0. if away else 1.
            dk = float(F[k]@(H@F[k])) if ai_away else float(d[k])
            t = _exact_step(criterion, dk, float(s[k]), float(tau), p, lo, hi)
            if criterion != "D" and 1+(dk-1)*t <= 0:
                k, away = a, False
                dk = float(F[k]@(H@F[k])) if ai_away else float(d[k])
                t = _exact_step(criterion, dk, float(s[k]), float(tau), p, 0., 1.)
            w *= 1-t
            w[k] += t
            if away and t == lo:
                w[k] = 0.
            if rank_updates:
                H, d = _d_away_update(F, H, d, k, t)
            elif ai_away:
                H, R, s, tau = _ai_away_update(F, C if criterion == "A" else B, (H, R, s, tau), k, t)
            iteration += 1
            continue
        if ai_updates:
            da, db, dab = F[a] @ R[a], F[b] @ R[b], F[a] @ R[b]
            z = R[a] @ R[b] if criterion == "A" else R[a] @ (B @ R[b])
        else:
            da, db = d[a], d[b]
            dab = F[a] @ (H @ F[b]) if criterion == "D" and not refresh else W[a] @ W[b]
        e1, e2 = da - db, (da * db - dab.square()).clamp_min(0)
        if criterion == "D":
            root = float(e1 / (2 * e2)) if e2 > 0 else float("inf")
        else:
            q = s[b] - s[a]
            c2 = s[a] * db + s[b] * da - 2 * (z if ai_updates else Gt[a] @ Gt[b]) * dab
            discriminant = c2.square() - (c2 * e1 + q * e2) * q
            denominator = c2 + discriminant.clamp_min(0).sqrt()
            root = float(-q / denominator) if discriminant >= 0 and denominator > 0 else float("inf")
        alpha = min(root, float(w[b]))
        w[a] += alpha
        w[b] -= alpha
        if rank_updates:
            H, d = _d_rank_update(F, H, d, a, b, alpha)
        elif ai_updates:
            H, R, s, tau = _ai_rank_update(F, C if criterion == "A" else B,
                                          (H, R, s, tau), a, b, alpha)
        iteration += 1


def _multiplicative_design(F, criterion, B, tol, max_iter, initial_weights):
    m, p = F.shape
    if criterion == "I":
        if (B is None or B.dtype != F.dtype or B.device != F.device
                or B.shape != (p, p) or not torch.allclose(B, B.mT)):
            raise ValueError("I requires symmetric float64 B matching F")
    elif B is not None:
        raise ValueError("B is only used for I")
    if initial_weights is None:
        w = F.new_full((m,), 1 / m)
    else:
        if (not isinstance(initial_weights, torch.Tensor) or initial_weights.dtype != F.dtype
                or initial_weights.device != F.device or initial_weights.shape != (m,)
                or not bool(torch.isfinite(initial_weights).all())
                or bool((initial_weights < 0).any()) or abs(float(initial_weights.sum()) - 1) > 1e-12):
            raise ValueError("initial_weights must match F and be finite nonnegative float64 (m,) summing to 1")
        w = initial_weights.clone()
    eye = torch.eye(p, dtype=F.dtype, device=F.device) if criterion == "A" else None
    for k in range(max_iter + 1):
        M = F.mT @ (w[:, None] * F)
        L = torch.linalg.cholesky(M)
        W = torch.linalg.solve_triangular(L.mT, F, upper=True, left=False)
        d = W.square().sum(1)
        if criterion == "D":
            s, tau = d, F.new_tensor(p)
        elif criterion == "A":
            V = torch.linalg.solve_triangular(L, eye, upper=False)
            s, tau = (W @ V).square().sum(1), V.square().sum()
        else:
            H = torch.cholesky_inverse(L)
            R = F @ H
            s, tau = (R * (R @ B)).sum(1).clamp_min(0), (B * H).sum()
        beta = float(tau / s.max())
        if beta >= 1 - tol or k == max_iter:
            value = (d_optimality(M) if criterion == "D" else
                     a_optimality(M) if criterion == "A" else i_optimality(M, B))
            return dict(weights=w, value=value, efficiency_bound=beta, iterations=k)
        if criterion == "D":
            w = w * d / p
        elif criterion == "A":
            v = w * s.sqrt()
            w = v / v.sum()
        else:
            v = w * s.sqrt()
            w = (w + v / v.sum()) / 2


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


def maximin_certificate(F: torch.Tensor, weights: torch.Tensor, criterion: str = "D", *,
                        B: torch.Tensor | None = None, lam: torch.Tensor | None = None,
                        tol: float = 1e-9, max_iter: int = 100_000) -> dict[str, torch.Tensor | float]:
    """Evaluate §161–§162 finite-scenario enclosures, not a maximin optimizer.

    Local approximate_design solves supply certified normalizer enclosures;
    no continuous-parameter or true-prior guarantee is made.
    """
    if (not isinstance(F, torch.Tensor) or F.dtype != torch.float64 or F.ndim != 3
            or F.shape[0] < 1 or criterion not in ("D", "A", "I")
            or weights.shape != F.shape[1:2]):
        raise ValueError("F must be float64 (K,m,p), weights (m,), criterion D/A/I")
    K, _, p = F.shape
    if criterion == "I" and (B is None or B.shape != (K, p, p)):
        raise ValueError("I requires matched B(K,p,p)")
    if lam is None:
        lam = F.new_full((K,), 1/K)
    if (lam.shape != (K,) or lam.dtype != F.dtype or lam.device != F.device
            or not bool(torch.isfinite(lam).all()) or bool((lam < 0).any())
            or abs(float(lam.sum())-1) > 1e-12):
        raise ValueError("lam must be a matching probability vector (K,)")
    local, bounds = _maximin_locals(F, criterion, B, tol, max_iter)
    return _maximin_evaluate(F, weights, criterion, B, lam, local, bounds)[1]


def maximin_rounding(F: torch.Tensor, weights: torch.Tensor, n: int, criterion: str = "D", *,
                     B: torch.Tensor | None = None, lam: torch.Tensor | None = None,
                     tol: float = 1e-9, max_iter: int = 100_000) -> dict[str, torch.Tensor | float]:
    """Round common weights with the finite-scenario bound of P3_GATE section 165.

    Bounds concern the approximate and best n-run optima, not float64 intervals.
    """
    if (not isinstance(F, torch.Tensor) or F.dtype != torch.float64 or F.ndim != 3
            or F.shape[0] < 1 or criterion not in ("D", "A", "I")
            or weights.shape != F.shape[1:2]):
        raise ValueError("F must be float64 (K,m,p), weights (m,), criterion D/A/I")
    K, _, p = F.shape
    if criterion == "I" and (B is None or B.shape != (K, p, p)):
        raise ValueError("I requires matched B(K,p,p)")
    if lam is None:
        lam = F.new_full((K,), 1/K)
    if (lam.shape != (K,) or lam.dtype != F.dtype or lam.device != F.device
            or not bool(torch.isfinite(lam).all()) or bool((lam < 0).any())
            or abs(float(lam.sum())-1) > 1e-12):
        raise ValueError("lam must be a matching probability vector (K,)")
    rounded = efficient_rounding(weights, n)
    x = rounded['counts'].to(dtype=F.dtype) / n
    local, bounds = _maximin_locals(F, criterion, B, tol, max_iter)
    before = _maximin_evaluate(F, weights, criterion, B, lam, local, bounds)[1]
    after = _maximin_evaluate(F, x, criterion, B, lam, local, bounds)[1]
    v, vx = before['scenario_values'], after['scenario_values']
    r = float(((vx-v).min()/p).exp() if criterion == "D" else (v/vx).min())
    return dict(counts=rounded['counts'], ids=rounded['ids'], epsilon=rounded['epsilon'], r=r,
                ratio_bound_weights=before['ratio_bound'], ratio_bound_direct=after['ratio_bound'],
                ratio_bound=max(after['ratio_bound'], min(1., r*before['ratio_bound'])),
                worst_efficiency_lower=after['worst_efficiency_lower'])


def _maximin_locals(F, criterion, B, tol, max_iter):
    local, bounds = [], []
    for j, X in enumerate(F):
        result = approximate_design(X, criterion, B=B[j] if criterion == "I" else None,
                                    tol=tol, max_iter=max_iter)
        Q = weighted_information(X, result['weights'])
        local.append(d_optimality(Q) if criterion == "D" else
                     -a_optimality(Q) if criterion == "A" else -i_optimality(Q, B[j]))
        bounds.append(result['efficiency_bound'])
    return torch.stack(local), F.new_tensor(bounds)


def _maximin_evaluate(F, weights, criterion, B, lam, local, bounds):
    K, _, p = F.shape
    values, sensitivities = [], []
    for j, X in enumerate(F):
        C = B[j] if criterion == "I" else torch.eye(p, dtype=F.dtype, device=F.device)
        M = weighted_information(X, weights)
        H = torch.cholesky_inverse(torch.linalg.cholesky(M))
        values.append(d_optimality(M) if criterion == "D" else
                      -a_optimality(M) if criterion == "A" else -i_optimality(M, C))
        R = X @ H
        sensitivities.append((X*R).sum(1) if criterion == "D" else (R*(R@C)).sum(1))
    values = torch.stack(values)
    sensitivity = torch.stack(sensitivities)
    if criterion == "D":
        low = ((values-local+p*bounds.log())/p).min()
        high = (lam*(values-local)/p).sum() + ((lam[:, None]*sensitivity/p).sum(0).max()).log()
        worst, ratio = low.exp(), (low-high).exp()
    else:
        T = (values/(bounds*local)).max()
        cost = (lam*values/local).sum()
        S = (lam[:, None]*sensitivity/local[:, None]).sum(0).max()
        worst, ratio = 1/T, cost.square()/S/T
    return sensitivity, dict(worst_efficiency_lower=float(worst), ratio_bound=float(ratio),
                scenario_values=values, local_values=local, local_bounds=bounds, lam=lam)


def _maximin_mirror_prox(F, local, bounds, tol, max_iter, delta):
    K, m, p = F.shape
    u = F.new_full((m,), 1 / m)
    log_v, log_l = u.log(), F.new_full((K,), 1 / K).log()
    v, lam = log_v.exp(), log_l.exp()

    def op(v_, l_):
        w_ = delta * u + (1 - delta) * v_
        L = torch.linalg.cholesky(weighted_information(F, w_.expand(K, -1)))
        l_val = (2 * L.diagonal(dim1=-2, dim2=-1).log().sum(-1) - local) / p
        Z = torch.linalg.solve_triangular(L, F.transpose(-1, -2), upper=False)
        d = (Z * Z).sum(-2) / p
        return -(1 - delta) * (l_ @ d), l_val

    def prox(lv, ll, eta, fv, fl):
        nv, nl = lv - eta * fv, ll - eta * fl
        return nv - torch.logsumexp(nv, 0), nl - torch.logsumexp(nl, 0)

    if max_iter == 0:
        cert = _maximin_evaluate(F, u, "D", None, lam, local, bounds)[1]
        reason = "certified" if cert['ratio_bound'] >= 1 - tol else "max_iter"
        return dict(weights=u.clone(), lam=lam.clone(),
                    worst_efficiency_lower=cert['worst_efficiency_lower'],
                    ratio_bound=cert['ratio_bound'], iterations=0,
                    temperature=0.0, reason=reason)
    fv, fl = op(v, lam)
    S_v, S_l, eta_prev = torch.zeros_like(v), torch.zeros_like(lam), 1.0
    for iteration in range(1, max_iter + 1):
        eta = min(1.0, 2.0 * eta_prev)
        while True:
            yv_log, yl_log = prox(log_v, log_l, eta, fv, fl)
            yv, yl = yv_log.exp(), yl_log.exp()
            fyv, fyl = op(yv, yl)
            dz = (float((yv - v).abs().sum()) ** 2 + float((yl - lam).abs().sum()) ** 2) ** 0.5
            df = (float((fyv - fv).abs().max()) ** 2 + float((fyl - fl).abs().max()) ** 2) ** 0.5
            if eta * df <= dz + 1e-13 * eta:
                break
            eta *= 0.5
        log_v, log_l = prox(log_v, log_l, eta, fyv, fyl)
        v, lam = log_v.exp(), log_l.exp()
        S_v, S_l, eta_prev = S_v + eta * yv, S_l + eta * yl, eta
        w_last = delta * u + (1 - delta) * v
        c_last = _maximin_evaluate(F, w_last, "D", None, lam, local, bounds)[1]
        # Renormalize averaged blocks: equals S_y / S_eta in exact arithmetic, removes float64 drift.
        v_avg, l_avg = S_v / S_v.sum(), S_l / S_l.sum()
        w_avg = delta * u + (1 - delta) * v_avg
        c_avg = _maximin_evaluate(F, w_avg, "D", None, l_avg, local, bounds)[1]
        if c_last['ratio_bound'] >= c_avg['ratio_bound']:
            w_out, l_out, cert = w_last, lam, c_last
        else:
            w_out, l_out, cert = w_avg, l_avg, c_avg
        if cert['ratio_bound'] >= 1 - tol or iteration == max_iter:
            reason = "certified" if cert['ratio_bound'] >= 1 - tol else "max_iter"
            return dict(weights=w_out.clone(), lam=l_out.clone(),
                        worst_efficiency_lower=cert['worst_efficiency_lower'],
                        ratio_bound=cert['ratio_bound'], iterations=iteration,
                        temperature=0.0, reason=reason)
        fv, fl = op(v, lam)


def maximin_design(F: torch.Tensor, criterion: str = "D", *, B: torch.Tensor | None = None,
                   tol: float = 1e-6, max_iter: int = 10_000,
                   initial_weights: torch.Tensor | None = None, local_tol: float = 1e-9,
                   local_max_iter: int = 100_000, method: str = "frank_wolfe",
                   delta: float = 0.5) -> dict[str, torch.Tensor | float | int | str]:
    """Optimize finite-scenario common weights by §163–§164 smoothed away-step Frank–Wolfe.

    Returns the original enclosed certificate, not a continuum or true-prior bound.
    Caps and numerical stops do not imply convergence or a rate.
    `lam` reproduces the returned certificate via `maximin_certificate(F, weights, criterion, lam=lam)`.
    method="mirror_prox" is the §180–§181 restricted adaptive entropic mirror-prox (D only);
    its weights are ≥ δ/m on every candidate, so it suits small, interior problems;
    the returned certificate is the §161 enclosure at the returned design.
    """
    if (not isinstance(F, torch.Tensor) or F.dtype != torch.float64 or F.ndim != 3
            or F.shape[0] < 1 or criterion not in ("D", "A", "I")):
        raise ValueError("F must be float64 (K,m,p), criterion D/A/I")
    if not 0 <= tol < 1 or type(max_iter) is not int or max_iter < 0:
        raise ValueError("require 0 <= tol < 1 and nonnegative integer max_iter")
    if method not in ("frank_wolfe", "mirror_prox"):
        raise ValueError("method must be 'frank_wolfe' or 'mirror_prox'")
    if method == "mirror_prox":
        if criterion != "D" or initial_weights is not None or not (0 < delta < 1):
            raise ValueError("mirror_prox requires criterion='D', initial_weights=None, 0 < delta < 1")
        local, bounds = _maximin_locals(F, criterion, B, local_tol, local_max_iter)
        return _maximin_mirror_prox(F, local, bounds, tol, max_iter, delta)
    K, m, p = F.shape
    if criterion == "I" and (B is None or B.shape != (K, p, p)):
        raise ValueError("I requires matched B(K,p,p)")
    w = F.new_full((m,), 1/m) if initial_weights is None else initial_weights.clone()
    if (w.shape != (m,) or w.dtype != F.dtype or w.device != F.device
            or not bool(torch.isfinite(w).all()) or bool((w < 0).any())
            or abs(float(w.sum())-1) > 1e-12):
        raise ValueError("initial_weights must be a matching probability vector")
    local, bounds = _maximin_locals(F, criterion, B, local_tol, local_max_iter)
    t, iteration, reason = 1., 0, None
    def objective(M):
        L = torch.linalg.cholesky(M)
        value = 2*L.diagonal(dim1=-2, dim2=-1).log().sum(-1) if criterion == "D" else (
            -torch.cholesky_inverse(L).diagonal(dim1=-2, dim2=-1).sum(-1)
            if criterion == "A" else -(B*torch.cholesky_inverse(L)).sum((-2, -1)))
        return (value-local)/p if criterion == "D" else value/local
    while True:
        M = weighted_information(F, w.expand(K, -1))
        z = objective(M)
        logsum = torch.logsumexp(-z/t, 0)
        lam = torch.softmax(-z/t, 0)
        sensitivity, certificate = _maximin_evaluate(F, w, criterion, B, lam, local, bounds)
        if reason is None:
            reason = "certified" if certificate['ratio_bound'] >= 1-tol else (
                "max_iter" if iteration == max_iter else None)
        if reason is not None:
            return dict(weights=w.clone(), lam=lam.clone(),
                        worst_efficiency_lower=certificate['worst_efficiency_lower'],
                        ratio_bound=certificate['ratio_bound'], iterations=iteration,
                        temperature=t, reason=reason)
        g = (lam[:, None]*sensitivity/(p if criterion == "D" else local[:, None])).sum(0)
        G = g.max()-w@g
        if G <= t:
            t /= 2
            if t < 1e-300:
                reason = "temperature"
            continue
        u = (g >= g.max()-1e-12*g.max().abs()).to(F.dtype)
        u /= u.sum()
        U = weighted_information(F, u.expand(K, -1))
        active = w > 0
        gmin = g[active].min()
        v = (active & (g <= gmin+1e-12*gmin.abs())).to(F.dtype)
        v /= v.sum()
        A = w@g-v@g
        fw = bool(G >= A)
        if fw:
            V, d, alpha_max, slope, drop = M, u-w, w.new_tensor(1.), G, active
        else:
            V = weighted_information(F, v.expand(K, -1))
            d = w-v
            neg = d < 0
            alpha_max = (-w[neg]/d[neg]).min()
            slope, drop = A, neg & (-w/d == alpha_max)
        for halving in range(61):
            alpha = alpha_max*2.**(-halving)
            trial = (1-alpha)*M+alpha*U if fw else M+alpha*(M-V)
            if bool((torch.linalg.cholesky_ex(trial).info == 0).all()) and (
                    -t*torch.logsumexp(-objective(trial)/t, 0) >= -t*logsum+alpha*slope/4):
                w = (1-alpha)*w+alpha*u if fw else w+alpha*d
                if not fw:
                    if alpha == alpha_max:
                        w[drop] = 0.
                    w.clamp_(min=0)
                w /= w.sum()
                iteration += 1
                break
        else:
            reason = "line_search"


def _project_simplex(a: torch.Tensor) -> torch.Tensor:
    u = torch.sort(a, descending=True).values
    cssv = torch.cumsum(u, dim=0) - 1.0
    k = torch.arange(1, a.numel() + 1, dtype=a.dtype, device=a.device)
    rho = int((u * k > cssv).nonzero()[-1].item())
    return (a - cssv[rho] / (rho + 1)).clamp(min=0.0)


def _project_spectraplex(A: torch.Tensor) -> torch.Tensor:
    vals, vecs = torch.linalg.eigh(0.5 * (A + A.T))
    return (vecs * _project_simplex(vals)) @ vecs.T


def _entropic_prox(u: torch.Tensor, G: torch.Tensor, eta: float, gw: torch.Tensor, Mw: torch.Tensor):
    un = u + eta * gw
    un = un - un.max()
    Gn = 0.5 * ((G - eta * Mw) + (G - eta * Mw).T)
    lam, Q = torch.linalg.eigh(Gn)
    lam = lam - lam[-1]
    Gn = (Q * lam) @ Q.T
    return un, Gn, torch.softmax(un, dim=0), (Q * torch.softmax(lam, dim=0)) @ Q.T


def e_optimal_design(
    F: torch.Tensor, *, tol: float = 1e-4, max_iter: int = 100_000, method: str = "extragradient"
) -> dict[str, torch.Tensor | float | int]:
    """E-optimal approximate design by §177 fixed-step, §183(a) adaptive, or §183(b) entropic mirror-prox.

    Returns L = value <= V <= upper = U (V the E-optimal lambda_min); efficiency_bound = L / U
    lower-bounds lambda_min(M(w_bar)) / V when V > 0. Ergodic rate U - L <= 2 L_bd / T (fixed),
    4 L_bd / T (adaptive), or 2 R (log N + log p) / T (entropic). Float64 bounds, not interval certificates.
    """
    if (not isinstance(F, torch.Tensor) or F.dtype != torch.float64 or F.ndim != 2
            or F.shape[1] < 1 or F.shape[0] < F.shape[1] or not bool(torch.isfinite(F).all())
            or not (0.0 <= tol < 1.0) or type(max_iter) is not int or max_iter < 1
            or method not in ("extragradient", "adaptive", "entropic")):
        raise ValueError(
            "F must be finite float64 (N, p) with N >= p >= 1, 0 <= tol < 1, "
            "int max_iter >= 1, method in ('extragradient', 'adaptive', 'entropic')"
        )
    N, p = F.shape
    w = F.new_full((N,), 1.0 / N)
    E = torch.eye(p, dtype=F.dtype, device=F.device) / p
    L_bd = float(F.square().sum(dim=1).square().sum().sqrt())
    if L_bd == 0.0:
        return dict(weights=w, value=0.0, upper=0.0, efficiency_bound=1.0, E=E, iterations=0)
    eta = 1.0 / L_bd
    w_sum = torch.zeros_like(w)
    E_sum = torch.zeros_like(E)
    w_bar, E_bar, L, U, T = w, E, 0.0, 0.0, 0
    if method == "extragradient":
        for T in range(1, max_iter + 1):
            wy = _project_simplex(w + eta * ((F @ E) * F).sum(dim=1))
            Ey = _project_spectraplex(E - eta * ((F * w[:, None]).T @ F))
            w = _project_simplex(w + eta * ((F @ Ey) * F).sum(dim=1))
            E = _project_spectraplex(E - eta * ((F * wy[:, None]).T @ F))
            w_sum += wy
            E_sum += Ey
            w_bar = w_sum / T
            E_bar = E_sum / T
            M_bar = (F * w_bar[:, None]).T @ F
            L = float(torch.linalg.eigvalsh(M_bar)[0])
            U = float(((F @ E_bar) * F).sum(dim=1).max())
            if U > 0.0 and L >= (1.0 - tol) * U:
                break
    elif method == "adaptive":
        eta_sum = 0.0
        for T in range(1, max_iter + 1):
            gw = ((F @ E) * F).sum(dim=1)
            Mw = (F * w[:, None]).T @ F
            if T > 1:
                eta *= 2.0
            while True:
                wy = _project_simplex(w + eta * gw)
                Ey = _project_spectraplex(E - eta * Mw)
                gwy = ((F @ Ey) * F).sum(dim=1)
                Mwy = (F * wy[:, None]).T @ F
                dF = float(((gwy - gw).square().sum() + (Mwy - Mw).square().sum()).sqrt())
                dy = float(((wy - w).square().sum() + (Ey - E).square().sum()).sqrt())
                if eta * dF <= dy + 1e-13 * eta:
                    break
                eta *= 0.5
            w = _project_simplex(w + eta * gwy)
            E = _project_spectraplex(E - eta * Mwy)
            w_sum += eta * wy
            E_sum += eta * Ey
            eta_sum += eta
            w_bar = w_sum / eta_sum
            E_bar = E_sum / eta_sum
            M_bar = (F * w_bar[:, None]).T @ F
            L = float(torch.linalg.eigvalsh(M_bar)[0])
            U = float(((F @ E_bar) * F).sum(dim=1).max())
            if U > 0.0 and L >= (1.0 - tol) * U:
                break
    else:
        u = torch.zeros(N, dtype=F.dtype, device=F.device)
        G = torch.zeros((p, p), dtype=F.dtype, device=F.device)
        eta, eta_sum = 1.0 / float(F.square().sum(dim=1).max()), 0.0
        for T in range(1, max_iter + 1):
            gw = ((F @ E) * F).sum(dim=1)
            Mw = (F * w[:, None]).T @ F
            if T > 1:
                eta *= 2.0
            while True:
                _, _, wy, Ey = _entropic_prox(u, G, eta, gw, Mw)
                gwy = ((F @ Ey) * F).sum(dim=1)
                Mwy = (F * wy[:, None]).T @ F
                da = float((gwy - gw).abs().max())
                dB = float(torch.linalg.eigvalsh(0.5 * ((Mwy - Mw) + (Mwy - Mw).T)).abs().max())
                dw = float((wy - w).abs().sum())
                dE = float(torch.linalg.eigvalsh(0.5 * ((Ey - E) + (Ey - E).T)).abs().sum())
                if eta * (da * da + dB * dB) ** 0.5 <= (dw * dw + dE * dE) ** 0.5 + 1e-13 * eta:
                    break
                eta *= 0.5
            u, G, w, E = _entropic_prox(u, G, eta, gwy, Mwy)
            w_sum += eta * wy
            E_sum += eta * Ey
            eta_sum += eta
            w_bar = w_sum / eta_sum
            E_bar = E_sum / eta_sum
            M_bar = (F * w_bar[:, None]).T @ F
            L = float(torch.linalg.eigvalsh(M_bar)[0])
            U = float(((F @ E_bar) * F).sum(dim=1).max())
            if U > 0.0 and L >= (1.0 - tol) * U:
                break
    return dict(weights=w_bar, value=L, upper=U, efficiency_bound=L / U if U > 0.0 else 0.0, E=E_bar, iterations=T)
