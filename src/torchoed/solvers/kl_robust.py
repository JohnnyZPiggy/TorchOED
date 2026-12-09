"""KL-ambiguity distributionally robust D-optimal approximate design (§186, §194)."""
import torch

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


def _scenario_stats(F: torch.Tensor, w: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    p = F.shape[-1]
    L = torch.linalg.cholesky((F * w[:, None]).transpose(-1, -2) @ F)
    l = (2.0 * L.diagonal(dim1=-2, dim2=-1).log().sum(-1) - c) / p
    Z = torch.linalg.solve_triangular(L, F.transpose(-1, -2), upper=False)
    return l, (Z * Z).sum(-2) / p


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


def kl_robust_design(F: torch.Tensor, prior: torch.Tensor, rho: float, *, c: torch.Tensor | None = None,
                     delta: float = 1e-3, steps: int = 2000, method: str = "supergradient",
                     tol: float = 1e-6) -> dict[str, torch.Tensor | float | int]:
    """KL-DRO D-efficiency by §186 projected supergradient or §194 entropic mirror-prox.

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
    if method not in ("supergradient", "mirror_prox"):
        raise ValueError("method must be 'supergradient' or 'mirror_prox'")
    if method == "mirror_prox" and (isinstance(tol, bool) or not isinstance(tol, (int, float))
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
