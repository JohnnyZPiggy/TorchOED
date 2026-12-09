"""Robust and parameter-box design bounds (P9 gate §175–§176)."""

import torch


def box_lower_bound(
    F0: torch.Tensor, J0: torch.Tensor, H: torch.Tensor, weights: torch.Tensor,
    half_widths: torch.Tensor, *, q: torch.Tensor | None = None, b0: float | None = None,
) -> dict[str, float]:
    """Lower bound on inf_box l(w, theta) = (log det M(w, theta) - c(theta)) / p (§175–§176).

    Float64 bounds, not interval certificates; ``H`` is the caller's Hessian operator-norm bound.
    """
    if F0.ndim != 2 or F0.shape[0] < 1 or F0.shape[1] < 1 or F0.dtype != torch.float64 or not torch.isfinite(F0).all():
        raise ValueError("invalid box_lower_bound inputs")
    m, p = F0.shape
    dev = F0.device
    q_w = torch.full((m,), 1.0 / m, dtype=torch.float64, device=dev) if q is None else q
    bad = (
        J0.ndim != 3 or J0.shape[:2] != (m, p) or J0.shape[2] < 1 or J0.dtype != torch.float64 or J0.device != dev or not torch.isfinite(J0).all()
        or H.shape != (m,) or H.dtype != torch.float64 or H.device != dev or not torch.isfinite(H).all() or (H < 0).any().item()
        or weights.shape != (m,) or weights.dtype != torch.float64 or weights.device != dev or not torch.isfinite(weights).all() or (weights < 0).any().item() or abs(weights.sum().item() - 1.0) > 1e-12
        or half_widths.shape != (J0.shape[2],) or half_widths.dtype != torch.float64 or half_widths.device != dev or not torch.isfinite(half_widths).all() or (half_widths < 0).any().item()
        or q_w.shape != (m,) or q_w.dtype != torch.float64 or q_w.device != dev or not torch.isfinite(q_w).all() or (q_w < 0).any().item() or abs(q_w.sum().item() - 1.0) > 1e-12
        or (b0 is not None and not torch.isfinite(torch.tensor(float(b0), dtype=torch.float64)).item())
    )
    if bad:
        raise ValueError("invalid box_lower_bound inputs")
    Mw, Mq = F0.T @ (weights[:, None] * F0), F0.T @ (q_w[:, None] * F0)
    ew, Vw = torch.linalg.eigh(0.5 * (Mw + Mw.T))
    eq, Vq = torch.linalg.eigh(0.5 * (Mq + Mq.T))
    if ew[0].item() <= 0.0 or eq[0].item() <= 0.0:
        raise ValueError("invalid box_lower_bound inputs")
    r = half_widths.norm()
    e_i = torch.linalg.matrix_norm(J0, ord=2) * r + 0.5 * H * (r * r)
    rho_i = 2.0 * F0.norm(dim=-1) * e_i + e_i * e_i
    rho_w, rho, delta = (weights * rho_i).sum(), rho_i.max(), eq[0]
    D_lo = (ew - rho_w).log().sum().item() if (ew[0] > rho_w).item() else float("-inf")
    W = (Vw * ew.rsqrt()) @ Vw.T
    t_i = torch.linalg.matrix_norm(torch.einsum("ab,ibc->iac", W, J0), ord=2) * r + 0.5 * ew[0].rsqrt() * H * (r * r)
    g_norm = (F0 @ W).norm(dim=-1)
    s = (weights * t_i * t_i).sum().sqrt().item()
    eps = min((weights * (2.0 * g_norm * t_i + t_i * t_i)).sum().item(), 2.0 * s + s * s)
    N_rel = ew.log().sum().item() + p * torch.log1p(torch.tensor(-eps, dtype=torch.float64)).item() if eps < 1.0 else float("-inf")
    Q = (Vq * eq.rsqrt()) @ Vq.T
    tq_i = torch.linalg.matrix_norm(torch.einsum("ab,ibc->iac", Q, J0), ord=2) * r + 0.5 * eq[0].rsqrt() * H * (r * r)
    gq_norm = (F0 @ Q).norm(dim=-1)
    kappa = (2.0 * gq_norm * tq_i + tq_i * tq_i).max().item()
    b0_val = eq.log().sum().item() + p * ((gq_norm * gq_norm).max() / p).log().item() if b0 is None else float(b0)
    rd = (rho / delta).item()
    l1p = lambda v: torch.log1p(torch.tensor(v, dtype=torch.float64)).item()
    return {
        "lower": (max(N_rel, D_lo) - b0_val) / p - l1p(min(kappa, rd)),
        "relative": (N_rel - b0_val) / p - l1p(kappa),
        "absolute": (D_lo - b0_val) / p - l1p(rd),
        "epsilon": eps, "kappa": kappa, "b0": b0_val,
    }


def box_hessian_bounds(
    model: str, x: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor
) -> torch.Tensor:
    """Closed-form Hessian operator-norm bounds H_i over a parameter box (P9 gate §185); float64 bounds, not interval certificates."""
    d = {"michaelis_menten": 2, "emax": 3, "exp_decay": 2, "logistic": 2}.get(model)
    bad = (
        d is None or x.ndim != 1 or x.shape[0] < 1 or x.dtype != torch.float64 or not torch.isfinite(x).all()
        or lower.shape != (d,) or lower.dtype != torch.float64 or lower.device != x.device or not torch.isfinite(lower).all()
        or upper.shape != (d,) or upper.dtype != torch.float64 or upper.device != x.device or not torch.isfinite(upper).all()
        or (lower > upper).any().item()
    )
    if bad:
        raise ValueError("invalid box_hessian_bounds inputs")
    if model in ("michaelis_menten", "emax"):
        k = 1 if model == "emax" else 0
        if (x < 0.0).any().item() or lower[k + 1].item() <= 0.0:
            raise ValueError("invalid box_hessian_bounds inputs")
        bx = lower[k + 1] + x
        C, D = 2.0 * x / (bx**3), 6.0 * x * torch.maximum(lower[k].abs(), upper[k].abs()) / (bx**4)
        return torch.sqrt(3.0 * C * C + D * D)
    if model == "exp_decay":
        if (x < 0.0).any().item():
            raise ValueError("invalid box_hessian_bounds inputs")
        eb = torch.exp(-lower[1] * x)
        C, D = (x * x) * eb, torch.maximum(lower[0].abs(), upper[0].abs()) * (x**3) * eb
        return torch.sqrt(3.0 * C * C + D * D)
    z_lo = lower[0] + torch.minimum(lower[1] * x, upper[1] * x)
    z_hi = upper[0] + torch.maximum(lower[1] * x, upper[1] * x)
    z_min = torch.where((z_lo <= 0.0) & (z_hi >= 0.0), torch.zeros_like(z_lo), torch.minimum(z_lo.abs(), z_hi.abs()))
    z_max = torch.maximum(z_lo.abs(), z_hi.abs())
    s_max, s_min = torch.exp(-0.5 * z_min) / (1.0 + torch.exp(-z_min)), torch.exp(-0.5 * z_max) / (1.0 + torch.exp(-z_max))
    s2 = lambda s: (s * (1.0 - 8.0 * s * s)).abs() * 0.25
    sc = 24.0**-0.5
    best = torch.maximum(s2(s_min), s2(s_max))
    best = torch.where((s_min <= sc) & (sc <= s_max), torch.maximum(best, torch.full_like(best, abs(sc * (1.0 - 8.0 * sc * sc)) * 0.25)), best)
    return ((1.0 + x * x) ** 1.5) * best
