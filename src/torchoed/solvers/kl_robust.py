"""KL-ambiguity distributionally robust D-optimal approximate design (§186, §194, §291)."""
import torch
from ..criteria.optimality import _cholesky_logdet, _scenario_stats

from ..operators.information import weighted_information
from ..operators.projections import _project_simplex


def _kl_div(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    nz = p > 0
    return (p[nz] * (p[nz].log() - q[nz].clamp_min(1e-300).log())).sum()


def _entropic_simplex(a: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    z = v.clamp_min(1e-300).log() - a
    return (z - torch.logsumexp(z, dim=0)).exp()


def _kl_ball_prox(a: torch.Tensor, lam: torch.Tensor, q: torch.Tensor, rho: float) -> torch.Tensor:
    """§194 (a) KL-ball entropic prox: argmin_{KL(pi||q)<=rho} <a, pi> + KL(pi||lam)."""
    if rho == 0.0:
        return q.clone()
    log_q, log_lam = q.log(), lam.clamp_min(1e-300).log()
    z = log_lam - a
    log_b = z - torch.logsumexp(z, dim=0)
    b = log_b.exp()
    if float((b * (log_b - log_q)).sum()) <= rho:
        return b
    h = log_lam - log_q - a
    lo, hi = 0.0, 1.0
    for _ in range(12):
        ts = torch.linspace(lo, hi, 33, dtype=q.dtype, device=q.device)
        zt = log_q[None, :] + ts[:, None] * h[None, :]
        lpt = zt - torch.logsumexp(zt, dim=1, keepdim=True)
        kls = (lpt.exp() * (lpt - log_q[None, :])).sum(dim=1)
        idx = max(0, min(31, int((kls <= rho).sum()) - 1))
        lo, hi = float(ts[idx]), float(ts[idx + 1])
    zt = log_q + lo * h
    return (zt - torch.logsumexp(zt, dim=0)).exp()


def _worst_prior(l: torch.Tensor, q: torch.Tensor, rho: float) -> tuple[torch.Tensor, float]:
    if rho == 0.0:
        return q.clone(), float((q * l).sum())
    l_min = l.min()
    span = l.max() - l_min
    if float(span) <= 1e-12:
        return q.clone(), float((q * l).sum())
    S = l <= l_min + 1e-12
    if rho >= float(-q[S].sum().log()):
        pi = torch.where(S, q, torch.zeros_like(q))
        return pi / pi.sum(), float(l_min)
    log_q, dl = q.log(), l - l_min

    def eval_a(la: torch.Tensor) -> tuple[torch.Tensor, float, float]:
        a = la.exp()
        z = -dl / a + log_q
        lse = torch.logsumexp(z, dim=0)
        log_pi = z - lse
        pi = log_pi.exp()
        return pi, float((pi * (log_pi - log_q)).sum()), float(l_min - a * lse - a * rho)

    ls = float(span.log())
    lo, hi = ls - 10.0, ls + 10.0
    while eval_a(l.new_tensor(lo))[1] <= rho:
        lo -= 10.0
    while eval_a(l.new_tensor(hi))[1] > rho:
        hi += 10.0
    for _ in range(20):
        las = torch.linspace(lo, hi, 33, dtype=q.dtype, device=q.device)
        z = -dl[None, :] / las.exp()[:, None] + log_q[None, :]
        lpi = z - torch.logsumexp(z, dim=1, keepdim=True)
        kls = (lpi.exp() * (lpi - log_q[None, :])).sum(dim=1)
        idx = max(0, min(31, int((kls > rho).sum()) - 1))
        lo, hi = float(las[idx]), float(las[idx + 1])
    pi, _, dual = eval_a(l.new_tensor(hi))
    return pi, dual


def _ftb(pairs: tuple[tuple[torch.Tensor, torch.Tensor], ...], step: float = 1.0) -> float:
    for x, dx in pairs:
        neg = dx < 0
        if bool(neg.any()):
            step = min(step, 0.99 * float((-x[neg] / dx[neg]).min()))
    return step


def _kl_interior(F: torch.Tensor, q: torch.Tensor, c_vec: torch.Tensor, rho: float,
                 steps: int, tol: float) -> dict[str, torch.Tensor | float | int]:
    """§291 (a)-(c), (e) primal-dual interior-point solver for KL-DRO D-optimal design."""
    K, m, p = F.shape
    ones_m, ones_k = F.new_ones((m,)), F.new_ones((K,))
    w, s, pi, zeta = F.new_full((m,), 1.0 / m), F.new_ones((m,)), q.clone(), F.new_ones((K,))
    alpha, sigma, t, lam, nu = 1.0, (rho if rho > 0.0 else 1.0), 1.0, 0.0, 0.0
    best_val, best_up, best_w, best_pi, it = -float("inf"), float("inf"), w.clone(), q.clone(), 0
    for it in range(1, steps + 1):
        w_n = w / w.sum()
        L = torch.linalg.cholesky((F * w_n[:, None]).transpose(-1, -2) @ F)
        l = (_cholesky_logdet(L) - c_vec) / p
        Z = torch.linalg.solve_triangular(L, F.transpose(-1, -2), upper=False)
        g = (Z * Z).sum(-2) / p
        G = g.transpose(0, 1)

        pi_w, val = _worst_prior(l, q, rho)
        if val > best_val:
            best_val, best_w = val, w_n.clone()
        pi_c = q if rho == 0.0 else (pi / pi.sum())
        if rho > 0.0 and (d_c := float(_kl_div(pi_c, q))) > rho:
            beta = rho / d_c
            pi_c = q + beta * (pi_c - q)
            if float(_kl_div(pi_c, q)) > rho:
                pi_c = q + (beta * (1.0 - 1e-12)) * (pi_c - q)
        u_w = float((pi_w * l).sum() + (pi_w @ g).max().log())
        u_c = float((pi_c * l).sum() + (pi_c @ g).max().log())
        pi_cur, up = (pi_c, u_c) if u_c < u_w else (pi_w, u_w)
        if up < best_up:
            best_up, best_pi = up, pi_cur.clone()
        if best_up - best_val <= tol:
            break

        Q = Z.transpose(-1, -2) @ Z
        r_e = float(w.sum()) - 1.0
        mat = F.new_zeros((m + 1, m + 1))
        mat[:m, m] = mat[m, :m] = ones_m
        if rho == 0.0:
            r_w, r_s = G @ q + s - lam, w * s - t
            if max(float(r_w.abs().max()), abs(r_e)) < 1e-2 * t and float(r_s.abs().max()) < 0.5 * t:
                t *= 0.2
                r_s = w * s - t
            A = torch.tensordot(q, Q * Q, dims=([0], [0])) / p
            A.diagonal().add_(s / w)
            mat[:m, :m] = A
            sol = torch.linalg.solve(mat, torch.cat((r_w - r_s / w, F.new_tensor([-r_e]))))
            dw, dlam = sol[:m], float(sol[m])
            ds = -(r_s + s * dw) / w
            step = _ftb(((w, dw), (s, ds)))
            w, s, lam = w + step * dw, s + step * ds, lam + step * dlam
            continue

        a = (pi / q).log() + 1.0
        r_w, r_pi = G @ pi + s - lam, l + alpha * a - zeta + nu
        r_d, r_f = float(_kl_div(pi, q)) + sigma - rho, float(pi.sum()) - 1.0
        r_s, r_zeta, r_alpha = w * s - t, pi * zeta - t, alpha * sigma - t
        if (max(float(r_w.abs().max()), float(r_pi.abs().max()), abs(r_d), abs(r_e), abs(r_f)) < 1e-2 * t
                and max(float(r_s.abs().max()), float(r_zeta.abs().max()), abs(r_alpha)) < 0.5 * t):
            t *= 0.2
            r_s, r_zeta, r_alpha = w * s - t, pi * zeta - t, alpha * sigma - t

        A = torch.tensordot(pi, Q * Q, dims=([0], [0])) / p
        A.diagonal().add_(s / w)
        u_rhs = -r_w + r_s / w
        v_rhs = -r_pi - a * ((-r_alpha + alpha * r_d) / sigma) - r_zeta / pi
        d_inv, c_a = pi / (alpha + zeta), alpha / sigma
        da = d_inv * a
        sm_scale = c_a / (1.0 + c_a * float((a * da).sum()))

        def b_inv(X: torch.Tensor) -> torch.Tensor:
            dx = d_inv[:, None] * X if X.ndim == 2 else d_inv * X
            return dx - sm_scale * (da[:, None] * (a @ dx)[None, :] if X.ndim == 2 else da * (a @ dx))

        b1 = b_inv(ones_k)
        s_b1 = float(b1.sum())
        z_vec = b1 / s_b1
        b_gt, b_v = b_inv(g), b_inv(v_rhs)
        mat[:m, :m] = A + G @ (b_gt - z_vec[:, None] * b_gt.sum(dim=0, keepdim=True))
        rhs_w = G @ (b_v - z_vec * b_v.sum() - z_vec * r_f) - u_rhs
        sol = torch.linalg.solve(mat, torch.cat((rhs_w, F.new_tensor([-r_e]))))
        dw, dlam = sol[:m], float(sol[m])
        b_rhs = b_inv(v_rhs - g @ dw)
        dnu = (float(b_rhs.sum()) + r_f) / s_b1
        dpi = b_rhs - b1 * dnu
        ds, dzeta = -(r_s + s * dw) / w, -(r_zeta + zeta * dpi) / pi
        adpi = float((a * dpi).sum())
        dsigma, dalpha = -r_d - adpi, (-r_alpha + alpha * r_d + alpha * adpi) / sigma

        step = _ftb(((w, dw), (pi, dpi), (s, ds), (zeta, dzeta)))
        if dalpha < 0.0:
            step = min(step, 0.99 * (-alpha / dalpha))
        if dsigma < 0.0:
            step = min(step, 0.99 * (-sigma / dsigma))
        w, pi, s, zeta = w + step * dw, pi + step * dpi, s + step * ds, zeta + step * dzeta
        lam, nu, alpha, sigma = lam + step * dlam, nu + step * dnu, alpha + step * dalpha, sigma + step * dsigma
    return {"weights": best_w, "prior": best_pi, "value": best_val, "upper": best_up, "iterations": it}


def kl_robust_design(F: torch.Tensor, prior: torch.Tensor, rho: float, *, c: torch.Tensor | None = None,
                     delta: float = 1e-3, steps: int = 2000, method: str = "supergradient",
                     tol: float = 1e-6) -> dict[str, torch.Tensor | float | int]:
    """KL-DRO D-efficiency by §186 supergradient, §194 mirror-prox, or §291 interior-point.

    Returns value <= tau_rho* <= upper for the finite scenarios; float64, not interval-certified.
    """
    if (not isinstance(F, torch.Tensor) or F.dtype != torch.float64 or F.ndim != 3
            or min(F.shape) < 1 or not bool(torch.isfinite(F).all())):
        raise ValueError("F must be a finite float64 (K, m, p) tensor")
    K, m, p = F.shape
    if (not isinstance(prior, torch.Tensor) or prior.shape != (K,) or prior.dtype != torch.float64
            or prior.device != F.device or not bool(torch.isfinite(prior).all())
            or bool((prior <= 0).any()) or abs(float(prior.sum()) - 1.0) > 1e-12):
        raise ValueError("prior must be a strictly positive float64 probability vector (K,)")
    if (isinstance(rho, bool) or not isinstance(rho, (int, float)) or rho != rho or abs(rho) == float("inf")
            or rho < 0.0 or isinstance(delta, bool) or not isinstance(delta, (int, float))
            or not (0.0 < delta < 1.0) or type(steps) is not int or steps < 1):
        raise ValueError("require finite rho >= 0, 0 < delta < 1, and int steps >= 1")
    if method not in ("supergradient", "mirror_prox", "interior"):
        raise ValueError("method must be 'supergradient', 'mirror_prox', or 'interior'")
    if method in ("mirror_prox", "interior") and (isinstance(tol, bool) or not isinstance(tol, (int, float))
                                                  or tol != tol or abs(tol) == float("inf") or tol < 0.0):
        raise ValueError("tol must be a finite float >= 0")
    c_vec = F.new_zeros((K,)) if c is None else c
    if (not isinstance(c_vec, torch.Tensor) or c_vec.shape != (K,) or c_vec.dtype != torch.float64
            or c_vec.device != F.device or not bool(torch.isfinite(c_vec).all())):
        raise ValueError("c must be a finite float64 (K,) tensor on F's device")
    u = F.new_full((m,), 1.0 / m)
    mu = float(torch.linalg.eigvalsh(weighted_information(F, u.expand(K, -1))).min())
    if mu <= 0.0:
        raise ValueError("each scenario's candidate rows must span R^p")
    rho_f = float(rho)
    if method == "interior":
        return _kl_interior(F, prior, c_vec, rho_f, steps, float(tol))
    if method == "mirror_prox":
        v, pi = u.clone(), prior.clone()
        v_sum, pi_sum, s_eta, eta_prev = F.new_zeros((m,)), F.new_zeros((K,)), 0.0, 0.5

        def op(v_: torch.Tensor, pi_: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            l_, d_ = _scenario_stats(F, (1.0 - delta) * v_ + delta * u, c_vec)
            return -(1.0 - delta) * (pi_ @ d_), l_

        fv, fpi = op(v, pi)
        for it in range(1, steps + 1):
            eta = 2.0 * eta_prev
            while True:
                yv = _entropic_simplex(eta * fv, v)
                ypi = _kl_ball_prox(eta * fpi, pi, prior, rho_f)
                fyv, fypi = op(yv, ypi)
                vp = _entropic_simplex(eta * fyv, v)
                pip = _kl_ball_prox(eta * fypi, pi, prior, rho_f)
                lhs = (eta * (((fyv - fv) * (yv - vp)).sum() + ((fypi - fpi) * (ypi - pip)).sum())
                       - _kl_div(yv, v) - _kl_div(ypi, pi) - _kl_div(vp, yv) - _kl_div(pip, ypi))
                if float(lhs) <= 1e-13 or (float((yv - v).abs().max()) <= 1e-15
                                           and float((ypi - pi).abs().max()) <= 1e-15):
                    break
                eta *= 0.5
            v, pi, eta_prev = vp, pip, eta
            s_eta += eta
            v_sum += eta * yv
            pi_sum += eta * ypi
            w_bar = (1.0 - delta) * (v_sum / v_sum.sum()) + delta * u
            pi_avg = pi_sum / pi_sum.sum()
            l_b, d_b = _scenario_stats(F, w_bar, c_vec)
            pi_w, value = _worst_prior(l_b, prior, rho_f)
            u_w = float((pi_w * l_b).sum() + (pi_w @ d_b).max().log())
            u_avg = float((pi_avg * l_b).sum() + (pi_avg @ d_b).max().log())
            pi_out, upper = (pi_avg, u_avg) if u_avg < u_w else (pi_w, u_w)
            if upper - value <= tol or it == steps:
                return {"weights": w_bar, "prior": pi_out, "value": value, "upper": upper, "iterations": it}
            fv, fpi = op(v, pi)
    G = (m ** 0.5) * (1.0 - delta) * float((F * F).sum(-1).max()) / (p * delta * mu)
    eta = (2.0 ** 0.5) / (G * (steps ** 0.5))
    v, w_sum, pi_sum = u.clone(), F.new_zeros((m,)), F.new_zeros((K,))
    for _ in range(steps):
        w = (1.0 - delta) * v + delta * u
        w_sum += w
        l, d = _scenario_stats(F, w, c_vec)
        pi, _ = _worst_prior(l, prior, rho_f)
        pi_sum += pi
        v = _project_simplex(v + eta * (1.0 - delta) * (pi @ d))
    w_bar = w_sum / steps
    l, d = _scenario_stats(F, w_bar, c_vec)
    pi_w, value = _worst_prior(l, prior, rho_f)
    pi_avg = pi_sum / steps
    u_w = float((pi_w * l).sum() + (pi_w @ d).max().log())
    u_avg = float((pi_avg * l).sum() + (pi_avg @ d).max().log())
    pi, upper = (pi_avg, u_avg) if u_avg < u_w else (pi_w, u_w)
    return {"weights": w_bar, "prior": pi, "value": value, "upper": upper, "iterations": steps}
