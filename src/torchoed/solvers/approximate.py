"""Finite-candidate approximate design solvers (P3 gate §149–§152, P5 gate §172)."""
import torch

from ..certificates.screening import screen_d, screen_kiefer
from ..criteria import a_optimality, d_optimality, i_optimality
from ..operators.low_rank import _ai_away_update, _ai_rank_update, _d_away_update, _d_rank_update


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
                       method: str = "pairwise",
                       screen_every: int = 0) -> dict[str, torch.Tensor | float | int]:
    """Return weights, public criterion value, efficiency bound and iterations.

    Uses P3_GATE §150 pairwise Frank–Wolfe and exact line searches. At
    max_iter the current design and its certificate are returned as-is.
    3D F(N,m,p) uses common weights and mean scenario criteria (§158–§159);
    its certificate concerns only the supplied finite scenarios.
    method="away" uses docs/P5_GATE.md section 172 exact away/toward steps (2D only).
    method="multiplicative" uses docs/P5_GATE.md §174 monotone updates (2D only;
    uniform start unless initial_weights is given, zeros stay zero, no iteration
    bound is proved, may need many iterations, returns as-is at max_iter).
    method="mirror" uses docs/P5_GATE.md §220 Burg mirror descent for 2D D/A
    (O(log t / t) rate for boundary optima; may need many iterations).
    screen_every >= 1 permanently removes §189 (a) (D) or §190 q=-1 (A) safe-screened
    rows during multiplicative or away steps, doubling the interval after a pass that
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
    if method not in ("pairwise", "away", "multiplicative", "mirror") or (method != "pairwise" and F.ndim == 3):
        raise ValueError("method must be pairwise, or away/multiplicative/mirror with 2D F")
    if method == "mirror" and (criterion not in ("D", "A") or B is not None):
        raise ValueError("method='mirror' requires criterion in ('D', 'A') and B is None")
    if screen_every > 0 and (criterion not in ("D", "A") or method not in ("multiplicative", "away") or F.ndim != 2 or B is not None):
        raise ValueError("screen_every >= 1 requires criterion in ('D', 'A'), method in ('multiplicative', 'away'), 2D F and B is None")
    if F.ndim == 3:
        return _prior_design(F, criterion, B, tol, max_iter, initial_weights, prior_batch_size)
    if method == "multiplicative":
        return _multiplicative_design(F, criterion, B, tol, max_iter, initial_weights, screen_every)
    if method == "mirror":
        return _mirror_design(F, criterion, tol, max_iter, initial_weights)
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
    F_orig = F
    active = torch.arange(F.shape[0], device=F.device) if screen_every > 0 else None
    screen_gap = screen_every
    next_screen = screen_every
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
                if active is not None:
                    F = F_orig
                    active = torch.arange(F_orig.shape[0], device=F_orig.device)
                    w = F_orig.new_zeros(F_orig.shape[0])
                    screen_gap = screen_every
                    next_screen = iteration + screen_every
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
            if active is not None:
                w_full = F_orig.new_zeros(F_orig.shape[0])
                w_full[active] = w
                W_full = torch.linalg.solve_triangular(L.mT, F_orig, upper=True, left=False)
                if criterion == "D":
                    eff_full = float(p / W_full.square().sum(1).max())
                else:
                    V_full = torch.linalg.solve_triangular(L, C, upper=False)
                    eff_full = float(V_full.square().sum() / (W_full @ V_full).square().sum(1).max())
                return dict(weights=w_full, value=value, efficiency_bound=eff_full, iterations=iteration)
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
            if active is not None and iteration == next_screen:
                mask = screen_d(F, w) if criterion == "D" else screen_kiefer(F, w, q=-1.0)
                if bool(mask.any()):
                    keep = ~mask
                    active = active[keep]
                    F = F[keep]
                    w = w[keep]
                    w = w / w.sum()
                    H = None
                    screen_gap = screen_every
                else:
                    screen_gap *= 2
                next_screen = iteration + screen_gap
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


def _multiplicative_design(F, criterion, B, tol, max_iter, initial_weights, screen_every=0):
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
    if screen_every > 0:
        active = torch.arange(m, device=F.device)
        F_act, screen_gap, next_screen = F, screen_every, screen_every
        for k in range(max_iter + 1):
            M = F_act.mT @ (w[:, None] * F_act)
            L = torch.linalg.cholesky(M)
            W = torch.linalg.solve_triangular(L.mT, F_act, upper=True, left=False)
            if criterion == "D":
                s, tau = W.square().sum(1), F.new_tensor(p)
            else:
                V = torch.linalg.solve_triangular(L, eye, upper=False)
                s, tau = (W @ V).square().sum(1), V.square().sum()
            beta = float(tau / s.max())
            if beta >= 1 - tol or k == max_iter:
                w_full = F.new_zeros(m)
                w_full[active] = w
                W_full = torch.linalg.solve_triangular(L.mT, F, upper=True, left=False)
                if criterion == "D":
                    eff_full = float(p / W_full.square().sum(1).max())
                    val = d_optimality(M)
                else:
                    V_full = torch.linalg.solve_triangular(L, eye, upper=False)
                    eff_full = float(V_full.square().sum() / (W_full @ V_full).square().sum(1).max())
                    val = a_optimality(M)
                return dict(weights=w_full, value=val, efficiency_bound=eff_full, iterations=k)
            if criterion == "D":
                w = w * s / p
            else:
                v = w * s.sqrt()
                w = v / v.sum()
            if k + 1 == next_screen:
                mask = screen_d(F_act, w) if criterion == "D" else screen_kiefer(F_act, w, q=-1.0)
                if bool(mask.any()):
                    keep = ~mask
                    active = active[keep]
                    F_act = F_act[keep]
                    w = w[keep]
                    w = w / w.sum()
                    screen_gap = screen_every
                else:
                    screen_gap *= 2
                next_screen = (k + 1) + screen_gap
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


def _burg_step(w: torch.Tensor, g: torch.Tensor, L_lip: float) -> torch.Tensor:
    d = 1.0 / w + g / L_lip
    u = d - d.min()
    buf = torch.empty_like(u)
    mu = 1.0
    for _ in range(60):
        torch.add(u, mu, out=buf).reciprocal_()
        total = float(buf.sum().item())
        if abs(total - 1.0) <= 1e-14:
            return buf.div_(total)
        mu += (total - 1.0) / float(torch.dot(buf, buf).item())
    torch.add(u, mu, out=buf).reciprocal_()
    return buf.div_(buf.sum())


def _mirror_design(F, criterion, tol, max_iter, initial_weights):
    m, p = F.shape
    if initial_weights is None:
        w = F.new_full((m,), 1.0 / m)
    else:
        if (not isinstance(initial_weights, torch.Tensor) or initial_weights.dtype != F.dtype
                or initial_weights.device != F.device or initial_weights.shape != (m,)
                or not bool(torch.isfinite(initial_weights).all())
                or bool((initial_weights <= 0).any()) or abs(float(initial_weights.sum()) - 1) > 1e-12):
            raise ValueError("initial_weights must match F and be strictly positive float64 (m,) summing to 1")
        w = initial_weights.clone()
    eye = torch.eye(p, dtype=F.dtype, device=F.device) if criterion == "A" else None
    L_lip = 1.0 if criterion == "D" else None
    M = F.mT @ (w[:, None] * F)
    L_chol = torch.linalg.cholesky(M)
    V = torch.linalg.solve_triangular(L_chol, eye, upper=False) if criterion == "A" else None
    tau = F.new_tensor(p) if criterion == "D" else V.square().sum()
    for k in range(max_iter + 1):
        W = torch.linalg.solve_triangular(L_chol.mT, F, upper=True, left=False)
        s = W.square().sum(1) if criterion == "D" else (W @ V).square().sum(1)
        beta = float(tau / s.max())
        if beta >= 1 - tol or k == max_iter:
            value = d_optimality(M) if criterion == "D" else a_optimality(M)
            return dict(weights=w, value=value, efficiency_bound=beta, iterations=k)
        g = -s
        if criterion == "D":
            w = _burg_step(w, g, 1.0)
            M = F.mT @ (w[:, None] * F)
            L_chol = torch.linalg.cholesky(M)
        else:
            phi_w = float(tau)
            if L_lip is None:
                L_lip = 2.0 * phi_w
            while True:
                v = _burg_step(w, g, L_lip)
                M_v = F.mT @ (v[:, None] * F)
                L_v, info = torch.linalg.cholesky_ex(M_v)
                if int(info.item()) == 0:
                    V_v = torch.linalg.solve_triangular(L_v, eye, upper=False)
                    tau_v = V_v.square().sum()
                    ratio = v / w
                    dh = float((ratio - torch.log(ratio) - 1.0).sum().item())
                    if float(tau_v) <= phi_w + float((g * (v - w)).sum().item()) + L_lip * dh:
                        w, M, L_chol, V, tau = v, M_v, L_v, V_v, tau_v
                        break
                L_lip *= 2.0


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
