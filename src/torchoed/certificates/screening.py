"""Safe candidate screening for D-optimal and finite-scenario maximin D designs (§189)."""

import torch

from ..operators.information import weighted_information


def screen_d(F: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Return a bool mask of candidates certified zero in every D-optimal design (§189 (a)).

    Uses the Harman-Pronzato threshold theta(e, p) on normalized sensitivities d_i = f_i^T M^-1 f_i / p;
    every True entry is safe for the exact problem, with the relative margin (1 - 1e-9) of §189 (f).
    """
    m, p = F.shape
    M = weighted_information(F, weights)
    L, info = torch.linalg.cholesky_ex(M)
    if int(info.item()) != 0:
        return torch.zeros(m, dtype=torch.bool, device=F.device)
    d = torch.linalg.solve_triangular(L, F.mT, upper=False).square().sum(dim=0) / p
    e = d.max() - 1.0
    if not bool(torch.isfinite(e)):
        return torch.zeros(m, dtype=torch.bool, device=F.device)
    e = e.clamp(min=0.0)
    if p == 1:
        theta = e.new_tensor(1.0)
    else:
        pe = p * e
        theta = 2.0 * (1.0 + e) / (2.0 + pe + (pe * (4.0 + pe - 4.0 / p)).sqrt())
    if not bool(torch.isfinite(theta)):
        return torch.zeros(m, dtype=torch.bool, device=F.device)
    return d < theta * (1.0 - 1e-9)


def screen_maximin(
    F: torch.Tensor, weights: torch.Tensor, *, c: torch.Tensor | None = None
) -> torch.Tensor:
    """Return a bool mask of candidates certified zero in every maximin D-optimal design (§189 (b)).

    Computes per-scenario thresholds b_j = max(explicit, downward-safe log-scale bisection) for
    l_j(w) = log det M_j(w)/p + c_j; every True entry is safe for the exact problem, with the
    relative margin (1 - 1e-9) of §189 (f).
    """
    K, m, p = F.shape
    M = weighted_information(F, weights.expand(K, m))
    L_chol, info = torch.linalg.cholesky_ex(M)
    if bool((info != 0).any()):
        return torch.zeros(m, dtype=torch.bool, device=F.device)
    offsets = torch.zeros(K, dtype=F.dtype, device=F.device) if c is None else c
    l_val = 2.0 * L_chol.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1) / p + offsets
    if not bool(torch.isfinite(l_val).all()):
        return torch.zeros(m, dtype=torch.bool, device=F.device)
    d = torch.linalg.solve_triangular(L_chol, F.mT, upper=False).square().sum(dim=-2) / p
    H = d.amax(dim=1)
    if not bool(torch.isfinite(H).all()):
        return torch.zeros(m, dtype=torch.bool, device=F.device)
    diff = l_val.min() - l_val
    if p == 1:
        b = diff.exp()
    else:
        H_clamped = H.clamp(min=1.0)
        rhs = p * diff
        lo = rhs - (p - 1) * (p * H_clamped / (p - 1)).log()
        b_exp = lo.exp()
        hi = H_clamped.log()
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            cond = mid + (p - 1) * ((p * H_clamped - mid.exp()) / (p - 1)).log() <= rhs
            lo = torch.where(cond, mid, lo)
            hi = torch.where(cond, hi, mid)
        b = torch.maximum(b_exp, lo.exp())
    return (d < b[:, None] * (1.0 - 1e-9)).all(dim=0)
