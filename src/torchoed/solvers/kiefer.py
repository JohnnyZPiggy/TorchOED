"""Monotone multiplicative optimizer for Kiefer Phi_q (q < 0) designs (§188, §191)."""
import torch

from ..criteria.kiefer import kiefer_certificate
from ..operators.information import weighted_information


def _finite(x: float) -> bool:
    return x == x and abs(x) != float("inf")


def _kiefer_line_derivatives(lam: torch.Tensor, z: torch.Tensor, q: float,
                             t: float, toward: bool) -> tuple[float, float, float]:
    a, b = (1.0 - t, t) if toward else (1.0 + t, -t)
    ap, bp = (-1.0, 1.0) if toward else (1.0, -1.0)
    zz = torch.outer(z, z)
    mu, V = torch.linalg.eigh(torch.diag(a * lam) + b * zz)
    if float(mu[0]) <= 0.0:
        inf = float("inf")
        return inf, inf, inf
    C = V.T @ (torch.diag(ap * lam) + bp * zz) @ V
    s = float(mu.pow(q).sum())
    h = q * mu.pow(q - 1.0)
    sp = float((h * torch.diagonal(C)).sum())
    diff = mu[:, None] - mu[None, :]
    close = diff.abs() <= 1e-8 * torch.maximum(mu[:, None], mu[None, :])
    diag_lim = q * (q - 1.0) * (0.5 * (mu[:, None] + mu[None, :])).pow(q - 2.0)
    H = torch.where(close, diag_lim, (h[:, None] - h[None, :]) / torch.where(close, torch.ones_like(diff), diff))
    return s, sp, float((H * C.square()).sum())


def _kiefer_line_search(lam: torch.Tensor, z: torch.Tensor, q: float,
                        s0: float, sp0: float, t_max: float, toward: bool) -> float:
    s_hi, sp_hi, _ = _kiefer_line_derivatives(lam, z, q, t_max, toward)
    if _finite(s_hi) and s_hi <= s0 and _finite(sp_hi) and sp_hi <= 0.0:
        return t_max
    _, _, spp0 = _kiefer_line_derivatives(lam, z, q, 0.0, toward)
    t_init = -sp0 / spp0 if (_finite(spp0) and spp0 > 0.0) else 0.5 * t_max
    lo, hi, t = 0.0, t_max, t_init if 0.0 < t_init < t_max else 0.5 * t_max
    for _ in range(100):
        s_t, sp_t, spp_t = _kiefer_line_derivatives(lam, z, q, t, toward)
        if not _finite(s_t) or not _finite(sp_t) or sp_t > 0.0:
            hi = t
        else:
            lo = t
            if abs(sp_t) <= 1e-14 * abs(sp0):
                break
        if hi - lo <= 1e-15 * t_max:
            break
        t_new = t - sp_t / spp_t if (_finite(sp_t) and _finite(spp_t) and spp_t > 0.0) else 0.5 * (lo + hi)
        t = t_new if lo < t_new < hi else 0.5 * (lo + hi)
    for _ in range(60):
        s_t, _, _ = _kiefer_line_derivatives(lam, z, q, t, toward)
        if _finite(s_t) and s_t <= s0:
            return t
        t *= 0.5
    return 0.0


def kiefer_design(F: torch.Tensor, q: float, *, rho: float | None = None, tol: float = 1e-6,
                  max_iter: int = 100_000, initial_weights: torch.Tensor | None = None,
                  method: str = "away") -> dict[str, torch.Tensor | float | int | str]:
    """Kiefer Phi_q (q < 0) approximate design optimizer: away-step FW (§200, default) or multiplicative (§188, §191).

    The default ``method="away"`` ignores ``rho`` and uses exact rank-one line search with away/drop steps (§200;
    linear rate in information-matrix space per §200 (b), no iteration-count guarantee claimed).
    ``rho`` applies only to ``method="multiplicative"`` (default ``rho = 1 / (1 - q)``, no iteration-rate claim);
    ``initial_weights`` for multiplicative must be strictly positive on nonzero rows (away can return exact zeros
    and cannot warm-start multiplicative). Float64; returns the §184 certificate
    ``efficiency_bound = S / max_i d_i <= eff(w)``.
    """
    if (not isinstance(F, torch.Tensor) or F.dtype != torch.float64 or F.ndim != 2
            or min(F.shape) < 1 or not bool(torch.isfinite(F).all())):
        raise ValueError("F must be a finite float64 (N, p) tensor")
    if isinstance(q, bool) or not isinstance(q, (int, float)) or not _finite(float(q)) or q >= 0.0:
        raise ValueError("kiefer_design requires finite q < 0 (for q = 0 use approximate_design)")
    if method not in ("multiplicative", "away"):
        raise ValueError("method must be 'multiplicative' or 'away'")
    r = -float(q)
    exp_rho = 1.0 / (r + 1.0) if rho is None else float(rho)
    if method == "multiplicative" and (
            isinstance(rho, bool) or (rho is not None and not isinstance(rho, (int, float)))
            or not _finite(exp_rho) or not (0.0 < exp_rho <= min(1.0, 1.0 / r))
            or (r == 1.0 and exp_rho == 1.0)):
        raise ValueError("rho must satisfy 0 < rho <= min(1, 1/r) and not (r == 1 and rho == 1)")
    if (isinstance(tol, bool) or not isinstance(tol, (int, float)) or not _finite(float(tol)) or tol < 0.0
            or type(max_iter) is not int or max_iter < 0):
        raise ValueError("require finite tol >= 0 and int max_iter >= 0")
    N = F.shape[0]
    nonzero = F.abs().sum(dim=1) > 0
    if initial_weights is None:
        w = F.new_full((N,), 1.0 / N)
    else:
        if (not isinstance(initial_weights, torch.Tensor) or initial_weights.shape != (N,)
                or initial_weights.dtype != torch.float64 or initial_weights.device != F.device
                or not bool(torch.isfinite(initial_weights).all()) or bool((initial_weights < 0).any())
                or bool((initial_weights[nonzero] <= 0).any()) or abs(float(initial_weights.sum()) - 1.0) > 1e-12):
            raise ValueError("initial_weights must be a float64 probability vector strictly positive on nonzero rows")
        w = initial_weights.clone()
    iterations, reason = 0, "max_iter"
    qf = float(q)
    inf_t = F.new_full((), float("inf"))
    for it in range(max_iter):
        lam, U = torch.linalg.eigh(weighted_information(F, w))
        FU = F @ U
        d = (FU.square() * lam.pow(qf - 1.0)).sum(dim=-1)
        S = float(lam.pow(qf).sum())
        i = int(d.argmax())
        d_max = float(d[i])
        if S / d_max >= 1.0 - tol:
            iterations, reason = it, "certified"
            break
        if method == "multiplicative":
            w = w * d.pow(exp_rho)
            w = w / w.sum()
        else:
            j = int(torch.where(w > 0.0, d, inf_t).argmin())
            wj = float(w[j])
            gap_to, gap_aw = d_max - S, (S - float(d[j])) if wj < 1.0 else -1.0
            if gap_to >= gap_aw:
                t = _kiefer_line_search(lam, FU[i], qf, S, qf * gap_to, 1.0, True)
                w = (1.0 - t) * w
                w[i] = w[i] + t
            else:
                t_max = wj / (1.0 - wj)
                t = _kiefer_line_search(lam, FU[j], qf, S, qf * gap_aw, t_max, False)
                w = (1.0 + t) * w
                w[j] = 0.0 if t == t_max else w[j] - t
            w = w.clamp_min(0.0)
            w = w / w.sum()
        iterations = it + 1
    cert = kiefer_certificate(F, w, q)
    if reason != "certified" and float(cert["efficiency_bound"]) >= 1.0 - tol:
        reason = "certified"
    return {"weights": w, "value": cert["value"], "efficiency_bound": cert["efficiency_bound"],
            "iterations": iterations, "reason": reason}
