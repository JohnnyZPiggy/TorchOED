"""KL-ambiguity distributionally robust D-optimal approximate design (§186)."""
import math
import torch

from ..operators.information import weighted_information
from ..operators.projections import _project_simplex


def _scenario_stats(F: torch.Tensor, w: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    K, _, p = F.shape
    L = torch.linalg.cholesky(weighted_information(F, w.expand(K, -1)))
    l = (2.0 * L.diagonal(dim1=-2, dim2=-1).log().sum(-1) - c) / p
    Z = torch.linalg.solve_triangular(L, F.transpose(-1, -2), upper=False)
    return l, (Z * Z).sum(-2) / p


def _worst_prior(l: torch.Tensor, q: torch.Tensor, rho: float) -> tuple[torch.Tensor, float]:
    if rho == 0.0:
        return q.clone(), float((q * l).sum())
    l_min = float(l.min())
    span = float(l.max()) - l_min
    if span <= 1e-12:
        return q.clone(), float((q * l).sum())
    S = l <= l_min + 1e-12
    if rho >= -math.log(float(q[S].sum())):
        pi = torch.where(S, q, torch.zeros_like(q))
        return pi / pi.sum(), l_min
    dl_l, lq_l = (l - l_min).tolist(), q.log().tolist()

    def eval_a(la: float) -> tuple[list[float], float, float]:
        a = math.exp(la)
        zs = [-x / a + y for x, y in zip(dl_l, lq_l)]
        mz = max(zs)
        es = [math.exp(z - mz) for z in zs]
        se = sum(es)
        lse = mz + math.log(se)
        ps = [e / se for e in es]
        return ps, sum(p * (z - lse - y) for p, z, y in zip(ps, zs, lq_l)), l_min - a * lse - a * rho

    lo, hi = math.log(span) - 10.0, math.log(span) + 10.0
    while eval_a(lo)[1] <= rho:
        lo -= 10.0
    while eval_a(hi)[1] > rho:
        hi += 10.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if eval_a(mid)[1] > rho:
            lo = mid
        else:
            hi = mid
    ps, _, dual = eval_a(hi)
    return q.new_tensor(ps), dual


def kl_robust_design(F: torch.Tensor, prior: torch.Tensor, rho: float, *, c: torch.Tensor | None = None,
                     delta: float = 1e-3, steps: int = 2000) -> dict[str, torch.Tensor | float | int]:
    """KL-DRO D-efficiency by §186 projected supergradient with U_rho certificate.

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
    if (isinstance(rho, bool) or not isinstance(rho, (int, float)) or not math.isfinite(rho) or rho < 0.0
            or isinstance(delta, bool) or not isinstance(delta, (int, float)) or not (0.0 < delta < 1.0)
            or type(steps) is not int or steps < 1):
        raise ValueError("require finite rho >= 0, 0 < delta < 1, and int steps >= 1")
    c_vec = F.new_zeros((K,)) if c is None else c
    if (not isinstance(c_vec, torch.Tensor) or c_vec.shape != (K,) or c_vec.dtype != torch.float64
            or c_vec.device != F.device or not bool(torch.isfinite(c_vec).all())):
        raise ValueError("c must be a finite float64 (K,) tensor on F's device")
    u = F.new_full((m,), 1.0 / m)
    mu = float(torch.linalg.eigvalsh(weighted_information(F, u.expand(K, -1))).min())
    if mu <= 0.0:
        raise ValueError("each scenario's candidate rows must span R^p")
    G = (m ** 0.5) * (1.0 - delta) * float((F * F).sum(-1).max()) / (p * delta * mu)
    eta = (2.0 ** 0.5) / (G * (steps ** 0.5))
    v, w_sum, pi_sum = u.clone(), F.new_zeros((m,)), F.new_zeros((K,))
    for _ in range(steps):
        w = (1.0 - delta) * v + delta * u
        w_sum += w
        l, d = _scenario_stats(F, w, c_vec)
        pi, _ = _worst_prior(l, prior, float(rho))
        pi_sum += pi
        v = _project_simplex(v + eta * (1.0 - delta) * (pi @ d))
    w_bar = w_sum / steps
    l, d = _scenario_stats(F, w_bar, c_vec)
    pi_w, value = _worst_prior(l, prior, float(rho))
    pi_avg = pi_sum / steps
    u_w = float((pi_w * l).sum() + (pi_w @ d).max().log())
    u_avg = float((pi_avg * l).sum() + (pi_avg @ d).max().log())
    pi, upper = (pi_avg, u_avg) if u_avg < u_w else (pi_w, u_w)
    return {"weights": w_bar, "prior": pi, "value": value, "upper": upper, "iterations": steps}
