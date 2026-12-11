"""Matrix-free A-optimal sensor-placement certificate (§209)."""

from collections.abc import Callable

import torch


def _batched_cg(
    apply_a: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    tol: float,
    max_iter: int,
) -> tuple[torch.Tensor, int]:
    x = torch.zeros_like(rhs)
    r = rhs.clone()
    p = r.clone()
    rs_old = (r * r).sum(dim=0)
    thresh = tol * torch.linalg.vector_norm(rhs, dim=0)
    iters = 0
    for it in range(1, max_iter + 1):
        if bool(torch.all(rs_old.sqrt() <= thresh)):
            true_r = rhs - apply_a(x)
            if bool(torch.all(torch.linalg.vector_norm(true_r, dim=0) <= thresh)):
                break
            r = true_r
            p = r.clone()
            rs_old = (r * r).sum(dim=0)
        ap = apply_a(p)
        p_ap = (p * ap).sum(dim=0)
        active = (rs_old > 0) & (p_ap > 0)
        alpha = torch.where(active, rs_old / torch.where(active, p_ap, 1.0), 0.0)
        x = x + p * alpha
        r = r - ap * alpha
        rs_new = (r * r).sum(dim=0)
        beta = torch.where(active, rs_new / torch.where(active, rs_old, 1.0), 0.0)
        p = r + p * beta
        rs_old = rs_new
        iters = it
    return x, iters


def sensor_a_certificate(
    U: torch.Tensor,
    weights: torch.Tensor,
    k: int,
    *,
    gamma_half: Callable[[torch.Tensor], torch.Tensor],
    gamma_norm_bound: float,
    sigma: float = 1.0,
    probes: int | None = None,
    eps: float = 0.1,
    delta: float = 0.05,
    cg_tol: float = 1e-8,
    cg_max_iter: int = 1000,
    generator: torch.Generator | None = None,
    probe_batch: int | None = None,
    gamma_trace_lower: float | None = None,
) -> dict[str, torch.Tensor | float | int]:
    """Matrix-free A-optimal sensor-placement certificate (§209, §229).

    ``efficiency_lower`` holds with probability >= 1 - delta for fresh probes;
    float64 bounds, not interval certificates; ``gamma_norm_bound`` must be certified.
    When ``probes`` is None, uses the §229 certified one-sided Bernstein probe count.
    """
    if U.ndim != 2 or not U.is_floating_point():
        raise ValueError("U must be a 2-D floating-point tensor")
    n, m = U.shape
    if not isinstance(k, int) or isinstance(k, bool) or k < 1 or k > m:
        raise ValueError("k must be an integer with 1 <= k <= m")
    if weights.ndim != 1 or weights.shape[0] != m:
        raise ValueError("weights must have shape (m,)")
    w = weights.to(dtype=U.dtype, device=U.device)
    if bool(torch.any(w < 0)) or bool(torch.any(w > 1)) or abs(float(w.sum().item()) - k) > 1e-9 * k:
        raise ValueError("weights must lie in [0, 1] with sum(weights) == k")
    if sigma <= 0.0 or gamma_norm_bound <= 0.0 or not (0.0 < eps < 1.0) or not (0.0 < delta < 1.0):
        raise ValueError("require sigma > 0, gamma_norm_bound > 0, 0 < eps < 1, 0 < delta < 1")
    if probes is not None and (not isinstance(probes, int) or isinstance(probes, bool) or probes < 1):
        raise ValueError("probes must be a positive integer")
    if probe_batch is not None and (not isinstance(probe_batch, int) or isinstance(probe_batch, bool) or probe_batch < 1):
        raise ValueError("probe_batch must be a positive integer")
    if gamma_trace_lower is not None and gamma_trace_lower <= 0.0:
        raise ValueError("gamma_trace_lower must be positive")

    inv_s2 = 1.0 / (sigma * sigma)

    def apply_a(v: torch.Tensor) -> torch.Tensor:
        return v + inv_s2 * (U @ (w[:, None] * (U.T @ v)))

    z_grad, cg_it_grad = _batched_cg(apply_a, U, cg_tol, cg_max_iter)
    res = U - apply_a(z_grad)
    h = torch.linalg.vector_norm(gamma_half(z_grad), dim=0)
    e = gamma_norm_bound * torch.linalg.vector_norm(res, dim=0)
    c_lower = (h - e).clamp_min(0.0).square()
    c_upper = (h + e).square()
    gap_upper = float(inv_s2 * (torch.topk((1.0 - w) * c_upper + w * c_lower, k).values.sum() - torch.dot(w, c_lower)))

    if probes is not None:
        s = probes
    else:
        log_inv_d = float(torch.log(torch.tensor(1.0 / delta, dtype=torch.float64)).item())
        s0 = int(torch.ceil(torch.tensor(8.0 * log_inv_d / (eps * eps), dtype=torch.float64)).item())
        tr_h = float(inv_s2 * torch.dot(w, (U * U).sum(dim=0)).item())
        b2 = gamma_norm_bound * gamma_norm_bound
        if gamma_trace_lower is None:
            rho = 1.0
        else:
            t_lo = float(gamma_trace_lower)
            mu_lo = max(t_lo / (1.0 + tr_h), (t_lo * t_lo) / (t_lo + b2 * tr_h))
            rho = min(1.0, b2 / mu_lo)
        s1 = max(1, int(torch.ceil(torch.tensor(4.0 * (1.0 + eps) * rho * log_inv_d / (eps * eps), dtype=torch.float64)).item()))
        s = min(s0, s1)
    gen_dev = generator.device if generator is not None else U.device
    b = probe_batch if probe_batch is not None else max(1, min(s, 256, 64_000_000 // n))
    total, cg_it_trace = 0.0, 0
    for done in range(0, s, b):
        b_c = min(b, s - done)
        v = (torch.randint(0, 2, (n, b_c), generator=generator, device=gen_dev) * 2 - 1).to(dtype=U.dtype, device=U.device)
        b_p = gamma_half(v)
        z_p, it_c = _batched_cg(apply_a, b_p, cg_tol, cg_max_iter)
        q_lo = (2.0 * (b_p * z_p).sum(dim=0) - (z_p * apply_a(z_p)).sum(dim=0)).clamp_min(0.0)
        total += float(q_lo.sum().item())
        cg_it_trace = max(cg_it_trace, it_c)
    phi_lower = total / s / (1.0 + eps)
    eff_lower = max(0.0, 1.0 - gap_upper / phi_lower) if phi_lower > 0.0 else 0.0

    return {
        "gap_upper": gap_upper,
        "phi_lower": phi_lower,
        "efficiency_lower": eff_lower,
        "c_lower": c_lower,
        "c_upper": c_upper,
        "probes": s,
        "delta": delta,
        "cg_iterations": max(cg_it_grad, cg_it_trace),
    }
