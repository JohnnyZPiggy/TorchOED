"""Safe candidate screening for D-optimal and finite-scenario maximin D designs (§189)."""

import torch
from ..operators.information import _gram


def screen_d(F: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Return a bool mask of candidates certified zero in every D-optimal design (§189 (a)).

    Uses the Harman-Pronzato threshold theta(e, p) on normalized sensitivities d_i = f_i^T M^-1 f_i / p;
    every True entry is safe for the exact problem, with the relative margin (1 - 1e-9) of §189 (f).
    """
    m, p = F.shape
    M = _gram(F, weights)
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
    M = _gram(F, weights)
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


def screen_kiefer(F: torch.Tensor, weights: torch.Tensor, q: float) -> torch.Tensor:
    """Return a bool mask of candidates certified zero in every Kiefer Phi_q-optimal design (§193 (c)-(e); §301 for A, r = 1)."""
    if isinstance(q, bool) or not isinstance(q, (int, float)) or q != q or abs(q) == float("inf") or q >= 0.0:
        raise ValueError("screen_kiefer requires finite q < 0")
    r, m = -float(q), F.shape[0]
    lam, U = torch.linalg.eigh(_gram(F, weights))
    if float(lam.min()) <= 0.0:
        return torch.zeros(m, dtype=torch.bool, device=F.device)
    S = (lam ** (-r)).sum()
    FU2 = (F @ U).square()
    d = (FU2 * (lam ** (-r - 1.0))).sum(dim=-1)
    D, row_norms2 = d.max(), F.square().sum(dim=-1)
    if not bool(torch.isfinite(S) and torch.isfinite(D)):
        return torch.zeros(m, dtype=torch.bool, device=F.device)
    g = (D - S).clamp_min(0.0)
    if float(g) <= 1e-12 * float(S):
        return d < S * (1.0 - 1e-9)
    R = row_norms2.max()
    E = (2.0 * g * (R ** (r + 2.0)) / (r + 1.0)).sqrt()
    ell = torch.maximum(S ** (-1.0 / r), lam.min() - E)
    if not bool(torch.isfinite(E) and torch.isfinite(ell)):
        return torch.zeros(m, dtype=torch.bool, device=F.device)
    mask_d = d + row_norms2 * (r + 1.0) * (ell ** (-r - 2.0)) * E < S * ((D / S) ** (-r)) * (1.0 - 1e-9)
    if r == 1.0:
        z = g * lam.max()
        alpha = 0.5 * (2.0 + z + (z * (z + 4.0)).sqrt())
        t_k = (FU2 / lam).sum(dim=-1)
        mask_c = (d.sqrt() + (alpha - 1.0) * (lam.min() ** -0.5) * t_k.sqrt()).square() < (S * S / D) * (1.0 - 1e-9)
        beta = (D / S - 1.0).clamp_min(0.0)
        lmin, lmax = lam.min(), lam.max()
        z301 = beta * lmax * S
        ell301 = 2.0 / (2.0 + z301 + (z301 * (z301 + 4.0)).sqrt())
        B = torch.minimum(
            (lmax / lmin).sqrt() * (1.0 / ell301 - 1.0),
            (S * beta * lmax * lmax / (ell301 * lmin)).sqrt(),
        )
        tau = torch.maximum(S / ((1.0 + beta) * (1.0 + B).square()), 1.0 / lmax)
        mask_e = d < tau * (1.0 - 1e-9) if bool(torch.isfinite(tau)) else torch.zeros_like(mask_c)
        return mask_c | mask_d | mask_e
    return mask_d


def screen_e(F: torch.Tensor, weights: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
    """Return a bool mask of candidates certified zero in every E-optimal design (§190 (b), G = 0 rule)."""
    M = _gram(F, weights)
    m, p = F.shape
    if (not isinstance(E, torch.Tensor) or E.shape != (p, p) or not bool(torch.isfinite(E).all())
            or not torch.allclose(E, E.mT, atol=1e-12, rtol=1e-12) or abs(float(torch.trace(E)) - 1.0) > 1e-12):
        raise ValueError("E must be a finite symmetric PSD (p, p) tensor with trace 1")
    E_sym = 0.5 * (E + E.mT)
    if float(torch.linalg.eigvalsh(E_sym)[0]) < -1e-12:
        raise ValueError("E must be a finite symmetric PSD (p, p) tensor with trace 1")
    L = float(torch.linalg.eigvalsh(M)[0])
    a = ((F @ E_sym) * F).sum(dim=-1)
    U = float(a.max())
    if U - L <= 1e-12 * max(U, 1.0):
        return a < U * (1.0 - 1e-9)
    return torch.zeros(m, dtype=torch.bool, device=F.device)
