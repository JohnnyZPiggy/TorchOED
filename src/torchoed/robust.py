"""Robust and parameter-box design bounds (P9 gate §175–§176)."""

from collections.abc import Callable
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
    model: str, x: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor,
    *, metric: torch.Tensor | None = None,
) -> torch.Tensor:
    """Closed-form Hessian operator-norm bounds H_i (or metric H'_i, §204, §206) over a box (P9 gate §185, §204, §206); float64 bounds, not interval certificates."""
    d = {"michaelis_menten": 2, "emax": 3, "exp_decay": 2, "logistic": 2}.get(model)
    bad = (
        d is None or x.ndim != 1 or x.shape[0] < 1 or x.dtype != torch.float64 or not torch.isfinite(x).all()
        or lower.shape != (d,) or lower.dtype != torch.float64 or lower.device != x.device or not torch.isfinite(lower).all()
        or upper.shape != (d,) or upper.dtype != torch.float64 or upper.device != x.device or not torch.isfinite(upper).all()
        or (lower > upper).any().item()
    )
    if bad:
        raise ValueError("invalid box_hessian_bounds inputs")
    if metric is not None:
        if (not isinstance(metric, torch.Tensor) or metric.shape != (d, d) or metric.dtype != torch.float64
                or metric.device != x.device or not bool(torch.isfinite(metric).all())
                or not torch.allclose(metric, metric.T, atol=1e-12, rtol=1e-12)
                or int(torch.linalg.cholesky_ex(0.5 * (metric + metric.T)).info.item()) != 0):
            raise ValueError(f"metric must be symmetric positive definite float64 ({d}, {d}) on x.device")
        Cm = 0.5 * (metric + metric.T)
        if model in ("michaelis_menten", "emax"):
            k = 1 if model == "emax" else 0
            if (x < 0.0).any().item() or lower[k + 1].item() <= 0.0:
                raise ValueError("invalid box_hessian_bounds inputs")
            c11, c12, c22 = Cm[k, k], Cm[k, k + 1], Cm[k + 1, k + 1]
            P = c11 + 2.0 * c22
            z_lo, z_hi = lower[k + 1] + x, upper[k + 1] + x
            best = torch.zeros_like(x)
            for a in (lower[k], upper[k]):
                r = 3.0 * a
                Q, R = -2.0 * c12 * r, c22 * (r * r)
                f2 = lambda z: (4.0 * x * x / (z**6)) * (P + Q / z + R / (z * z))
                best = torch.maximum(best, torch.maximum(f2(z_lo), f2(z_hi)))
                disc = 49.0 * Q * Q - 192.0 * P * R
                if disc.item() >= 0.0:
                    sd = torch.sqrt(disc)
                    for rt in ((-7.0 * Q - sd) / (12.0 * P), (-7.0 * Q + sd) / (12.0 * P)):
                        inside = (rt > z_lo) & (rt < z_hi)
                        z_ev = torch.where(inside, rt, z_lo)
                        best = torch.where(inside, torch.maximum(best, f2(z_ev)), best)
            return torch.sqrt(best.clamp(min=0.0))
        if model == "exp_decay":
            if (x < 0.0).any().item():
                raise ValueError("invalid box_hessian_bounds inputs")
            c11, c12, c22 = Cm[0, 0], Cm[0, 1], Cm[1, 1]
            P = c11 + 2.0 * c22
            x2 = x * x
            fac = (x2 * x2) * torch.exp(-2.0 * lower[1] * x)
            vals = [fac * (P - 2.0 * c12 * a * x + c22 * (a * a) * x2) for a in (lower[0], upper[0])]
            return torch.sqrt(torch.maximum(vals[0], vals[1]).clamp(min=0.0))
        scale = (1.0 + x * x) * torch.sqrt((Cm[0, 0] + 2.0 * Cm[0, 1] * x + Cm[1, 1] * x * x).clamp(min=0.0))
    elif model in ("michaelis_menten", "emax"):
        k = 1 if model == "emax" else 0
        if (x < 0.0).any().item() or lower[k + 1].item() <= 0.0:
            raise ValueError("invalid box_hessian_bounds inputs")
        bx = lower[k + 1] + x
        C, D = 2.0 * x / (bx**3), 6.0 * x * torch.maximum(lower[k].abs(), upper[k].abs()) / (bx**4)
        return torch.sqrt(3.0 * C * C + D * D)
    elif model == "exp_decay":
        if (x < 0.0).any().item():
            raise ValueError("invalid box_hessian_bounds inputs")
        eb = torch.exp(-lower[1] * x)
        C, D = (x * x) * eb, torch.maximum(lower[0].abs(), upper[0].abs()) * (x**3) * eb
        return torch.sqrt(3.0 * C * C + D * D)
    else:
        scale = (1.0 + x * x) ** 1.5
    z_lo = lower[0] + torch.minimum(lower[1] * x, upper[1] * x)
    z_hi = upper[0] + torch.maximum(lower[1] * x, upper[1] * x)
    z_min = torch.where((z_lo <= 0.0) & (z_hi >= 0.0), torch.zeros_like(z_lo), torch.minimum(z_lo.abs(), z_hi.abs()))
    z_max = torch.maximum(z_lo.abs(), z_hi.abs())
    s_max, s_min = torch.exp(-0.5 * z_min) / (1.0 + torch.exp(-z_min)), torch.exp(-0.5 * z_max) / (1.0 + torch.exp(-z_max))
    s2 = lambda s: (s * (1.0 - 8.0 * s * s)).abs() * 0.25
    sc = 24.0**-0.5
    best = torch.maximum(s2(s_min), s2(s_max))
    best = torch.where((s_min <= sc) & (sc <= s_max), torch.maximum(best, torch.full_like(best, abs(sc * (1.0 - 8.0 * sc * sc)) * 0.25)), best)
    return scale * best


def box_affine_bound(
    F0: torch.Tensor, J0: torch.Tensor, H: torch.Tensor, weights: torch.Tensor,
    half_widths: torch.Tensor, *, M0: torch.Tensor | None = None, whiten: bool = False,
    hessian_metric: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> dict[str, float]:
    """Piecewise-affine second-order box lower bound on inf_B l(w, theta) (P9 gate §197 (b)-(d), §202, §204).

    Float64 bounds, not interval certificates; valid for any symmetric positive definite M0 (§197 (c)).
    With ``whiten=True`` (§202), ``hessian_metric`` supplies the §204 metric bound H'(C) instead of ||W|| H.
    """
    if hessian_metric is not None and not whiten:
        raise ValueError("hessian_metric requires whiten=True")
    if F0.ndim != 2 or F0.shape[0] < 1 or F0.shape[1] < 1 or F0.dtype != torch.float64 or not torch.isfinite(F0).all():
        raise ValueError("invalid box_affine_bound inputs")
    m, p = F0.shape
    dev = F0.device
    if (J0.ndim != 3 or J0.shape[:2] != (m, p) or J0.shape[2] < 1 or J0.dtype != torch.float64 or J0.device != dev or not torch.isfinite(J0).all()
            or H.shape != (m,) or H.dtype != torch.float64 or H.device != dev or not torch.isfinite(H).all() or (H < 0).any().item()
            or weights.shape != (m,) or weights.dtype != torch.float64 or weights.device != dev or not torch.isfinite(weights).all() or (weights < 0).any().item() or abs(weights.sum().item() - 1.0) > 1e-12
            or half_widths.shape != (J0.shape[2],) or half_widths.dtype != torch.float64 or half_widths.device != dev or not torch.isfinite(half_widths).all() or (half_widths < 0).any().item()):
        raise ValueError("invalid box_affine_bound inputs")
    Mw = F0.T @ (weights[:, None] * F0)
    ew, Vw = torch.linalg.eigh(0.5 * (Mw + Mw.T))
    if ew[0].item() <= 0.0:
        raise ValueError("invalid box_affine_bound inputs")
    if M0 is None:
        from .approximate import approximate_design
        v = approximate_design(F0, "D", tol=1e-12)["weights"]
        M0_mat = F0.T @ (v[:, None] * F0)
    else:
        if (M0.shape != (p, p) or M0.dtype != torch.float64 or M0.device != dev
                or not torch.isfinite(M0).all() or not torch.allclose(M0, M0.T, atol=1e-12, rtol=1e-12)):
            raise ValueError("M0 must be symmetric positive definite float64 (p, p)")
        M0_mat = M0
    e0, V0 = torch.linalg.eigh(0.5 * (M0_mat + M0_mat.T))
    if e0[0].item() <= 0.0:
        raise ValueError("M0 must be symmetric positive definite float64 (p, p)")
    R = half_widths.norm()
    Mw_inv, A = (Vw / ew) @ Vw.T, (V0 / e0) @ V0.T
    if whiten:
        W, W0 = (Vw * ew.rsqrt()) @ Vw.T, (V0 * e0.rsqrt()) @ V0.T
        if hessian_metric is None:
            H_num, H_den = H * ew[0].rsqrt(), H * e0[0].rsqrt()
        else:
            H_num = hessian_metric(0.5 * (Mw_inv + Mw_inv.T))
            H_den = hessian_metric(0.5 * (A + A.T))
            for Hm in (H_num, H_den):
                if Hm.shape != (m,) or not bool(torch.isfinite(Hm).all()) or bool((Hm < 0.0).any()):
                    raise ValueError("hessian_metric must return finite non-negative shape (m,)")
        F_i, J_i = (F0 @ W).norm(dim=-1), torch.linalg.matrix_norm(torch.einsum("ab,ibc->iac", W, J0), ord=2)
        e_i = J_i * R + 0.5 * H_num * (R * R)
        B_i, C_i, E_i = F_i + e_i, J_i + H_num * R, 2.0 * F_i * e_i + e_i * e_i
        mu = (1.0 - (weights * E_i).sum()).item()
        F_d, J_d = (F0 @ W0).norm(dim=-1), torch.linalg.matrix_norm(torch.einsum("ab,ibc->iac", W0, J0), ord=2)
        e_d = J_d * R + 0.5 * H_den * (R * R)
        K2 = ((J_d + H_den * R) ** 2 + (F_d + e_d) * H_den).max().item()
    else:
        F_i, J_i, H_num = F0.norm(dim=-1), torch.linalg.matrix_norm(J0, ord=2), H
        e_i = J_i * R + 0.5 * H_num * (R * R)
        B_i, C_i, E_i = F_i + e_i, J_i + H_num * R, 2.0 * F_i * e_i + e_i * e_i
        mu = (ew[0] - (weights * E_i).sum()).item()
        K2 = ((C_i * C_i + B_i * H_num).max() / e0[0]).item()
    g_w = 2.0 * torch.einsum("i,ia,ab,ibj->j", weights, F0, Mw_inv, J0)
    a_i = ((F0 @ A) * F0).sum(dim=-1) - p
    b_ij = 2.0 * torch.einsum("ibj,ba,ia->ij", J0, A, F0)
    diff = g_w[None, :] - b_ij
    affine_raw = (-a_i - (diff.abs() * half_widths[None, :]).sum(dim=-1)).min().item()
    logdet_M0, logdet_Mw = e0.log().sum().item(), ew.log().sum().item()
    if mu > 0.0:
        P = 2.0 * (weights * B_i * C_i).sum().item()
        Q = 2.0 * (weights * (C_i * C_i + B_i * H_num)).sum().item()
        K1 = 0.5 * p * (Q / mu + (P * P) / (mu * mu))
        lower = (logdet_Mw - logdet_M0 + affine_raw - (K1 + K2) * (R.item() ** 2)) / p
    else:
        K1, lower = float("inf"), float("-inf")
    return {"lower": float(lower), "mu": float(mu), "K1": float(K1), "K2": float(K2),
            "affine": float(affine_raw / p), "C": float(diff.norm(dim=-1).max().item() / p),
            "logdet_M0": float(logdet_M0)}


def box_a_bound(
    F0: torch.Tensor, J0: torch.Tensor, H: torch.Tensor, weights: torch.Tensor,
    half_widths: torch.Tensor, *, reference_weights: torch.Tensor | None = None,
) -> dict[str, float]:
    """Lower bound on inf_B log eff_A(w, theta) = log(Phi*(theta) / Phi(w, theta)) (P9 gate §215).

    Float64 bounds, not interval certificates; ``H`` is the caller's §185 Hessian operator-norm bound.
    """
    if F0.ndim != 2 or F0.shape[0] < 1 or F0.shape[1] < 1 or F0.dtype != torch.float64 or not torch.isfinite(F0).all():
        raise ValueError("invalid box_a_bound inputs")
    m, p = F0.shape
    dev = F0.device
    bad = (
        J0.ndim != 3 or J0.shape[:2] != (m, p) or J0.shape[2] < 1 or J0.dtype != torch.float64 or J0.device != dev or not torch.isfinite(J0).all()
        or H.shape != (m,) or H.dtype != torch.float64 or H.device != dev or not torch.isfinite(H).all() or (H < 0).any().item()
        or weights.shape != (m,) or weights.dtype != torch.float64 or weights.device != dev or not torch.isfinite(weights).all() or (weights < 0).any().item() or abs(weights.sum().item() - 1.0) > 1e-12
        or half_widths.shape != (J0.shape[2],) or half_widths.dtype != torch.float64 or half_widths.device != dev or not torch.isfinite(half_widths).all() or (half_widths < 0).any().item()
        or (reference_weights is not None and (reference_weights.shape != (m,) or reference_weights.dtype != torch.float64 or reference_weights.device != dev or not torch.isfinite(reference_weights).all() or (reference_weights < 0).any().item() or abs(reference_weights.sum().item() - 1.0) > 1e-12))
    )
    if bad:
        raise ValueError("invalid box_a_bound inputs")
    A = F0.T @ (weights[:, None] * F0)
    ew, Vw = torch.linalg.eigh(0.5 * (A + A.T))
    if ew[0].item() <= 0.0:
        raise ValueError("invalid box_a_bound inputs")
    F_i = F0.norm(dim=-1)
    J_i = torch.linalg.matrix_norm(J0, ord=2)
    R = half_widths.norm()
    e_i = J_i * R + 0.5 * H * (R * R)
    E = (weights * (2.0 * F_i * e_i + e_i * e_i)).sum().item()
    U1 = (1.0 / (ew - E)).sum().item() if ew[0].item() > E else float("inf")
    W = (Vw * ew.rsqrt()) @ Vw.T
    z_norm = (F0 @ W).norm(dim=-1)
    q_i = ew[0].rsqrt() * e_i
    eta = (weights * (2.0 * z_norm * q_i + q_i * q_i)).sum().item()
    U2 = (1.0 / ew).sum().item() / (1.0 - eta) if eta < 1.0 else float("inf")
    U = min(U1, U2)

    def _l1(w0: torch.Tensor) -> float:
        A0 = F0.T @ (w0[:, None] * F0)
        e0, V0 = torch.linalg.eigh(0.5 * (A0 + A0.T))
        if e0[0].item() <= 0.0:
            raise ValueError("reference_weights yields singular information matrix")
        Z = (V0 / e0) @ V0.T
        tr_Z = (1.0 / e0).sum()
        D = ((F0 @ Z).norm(dim=-1) + (1.0 / e0[0]) * e_i).pow(2).max()
        return ((tr_Z * tr_Z) / D).item()

    lower_self = _l1(weights)
    if reference_weights is None:
        from .approximate import approximate_design
        ref_w = approximate_design(F0, "A", tol=1e-12)["weights"]
        assert isinstance(ref_w, torch.Tensor)
    else:
        ref_w = reference_weights
    lower_reference = _l1(ref_w)
    L2 = (p * p) / ((F_i + e_i).pow(2).max().item())
    L = max(lower_self, lower_reference, L2)
    l_a = (
        min(0.0, torch.tensor(L / U, dtype=torch.float64).log().item())
        if (U < float("inf") and L > 0.0)
        else float("-inf")
    )
    return {
        "l_a": float(l_a), "upper": float(U), "lower": float(L),
        "lower_self": float(lower_self), "lower_reference": float(lower_reference),
        "E": float(E), "eta": float(eta),
    }


def box_maximin_design(
    features: Callable[[torch.Tensor], torch.Tensor],
    hessian_bounds: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    criterion: str = "D",
    eps: float = 0.1,
    tol: float = 1e-6,
    max_boxes: int = 4096,
    max_rounds: int = 50,
    whiten: bool = False,
    metric_hessian_bounds: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> dict[str, torch.Tensor | float | int | str]:
    """Branch-and-bound maximin D- or A-optimal design over a parameter box (P9 gate §195 (b), §197 (d), §204, §215).

    Certifies tau* in [lower, upper] in standardized log-efficiency units:
    ``(log det M - phi) / p`` for D, ``log(Phi* / Phi)`` for A.
    Float64 bounds, not interval certificates; worst-case O(eps^-d) boxes (§197 (e)).
    """
    if criterion not in ("D", "A"):
        raise ValueError("criterion must be 'D' or 'A'")
    if criterion == "A" and (whiten or metric_hessian_bounds is not None):
        raise ValueError("whiten and metric_hessian_bounds are not supported for criterion='A'")
    if metric_hessian_bounds is not None and not whiten:
        raise ValueError("metric_hessian_bounds requires whiten=True")
    if (not isinstance(lower, torch.Tensor) or not isinstance(upper, torch.Tensor)
            or lower.ndim != 1 or lower.shape[0] < 1 or upper.shape != lower.shape
            or lower.dtype != torch.float64 or upper.dtype != torch.float64
            or lower.device != upper.device or not bool(torch.isfinite(lower).all())
            or not bool(torch.isfinite(upper).all()) or bool((lower > upper).any())):
        raise ValueError("lower and upper must be finite float64 (d,) tensors with lower <= upper")
    def _fin(x: float) -> bool:
        return x == x and abs(x) != float("inf")

    if (isinstance(eps, bool) or not isinstance(eps, (int, float)) or not _fin(float(eps)) or eps <= 0.0
            or isinstance(tol, bool) or not isinstance(tol, (int, float)) or not _fin(float(tol)) or not (0.0 <= tol < 1.0)
            or type(max_boxes) is not int or max_boxes < 1
            or type(max_rounds) is not int or max_rounds < 1):
        raise ValueError("require finite eps > 0, 0 <= tol < 1, and int max_boxes, max_rounds >= 1")
    from .approximate import approximate_design, maximin_design

    jac_fn = torch.func.jacrev(features)
    m_ref: int | None = None
    p_ref: int | None = None

    def make_box(lo: torch.Tensor, hi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        nonlocal m_ref, p_ref
        c, hw = 0.5 * (lo + hi), 0.5 * (hi - lo)
        Fc = features(c)
        if Fc.ndim != 2 or Fc.dtype != torch.float64 or Fc.device != lo.device:
            raise ValueError("features(theta) must return float64 (m, p) on lower's device")
        if m_ref is None:
            m_ref, p_ref = int(Fc.shape[0]), int(Fc.shape[1])
        elif Fc.shape != (m_ref, p_ref):
            raise ValueError("features(theta) shape mismatch across boxes")
        J0 = jac_fn(c)
        Hb = hessian_bounds(lo, hi)
        if Hb.shape != (m_ref,):
            raise ValueError("hessian_bounds(lo, hi) must return shape (m,)")
        v = approximate_design(Fc, criterion, tol=1e-12)["weights"]
        assert isinstance(v, torch.Tensor)
        ref = Fc.T @ (v[:, None] * Fc) if criterion == "D" else v
        return (lo, hi, hw, Fc, J0, Hb, ref)

    boxes = [make_box(lower.clone(), upper.clone())]
    best_lower, best_upper = float("-inf"), float("inf")
    best_w: torch.Tensor | None = None
    for rnd in range(1, max_rounds + 1):
        F_stack = torch.stack([b[3] for b in boxes], dim=0)
        res = maximin_design(F_stack, criterion, tol=tol)
        w_t = res["weights"]
        assert isinstance(w_t, torch.Tensor)
        f_t = torch.tensor(float(res["worst_efficiency_lower"]), dtype=torch.float64).log().item()
        U_t = f_t - torch.tensor(float(res["ratio_bound"]), dtype=torch.float64).log().item()
        if criterion == "D":
            L_vals = [
                box_affine_bound(
                    b[3], b[4], b[5], w_t, b[2], M0=b[6], whiten=whiten,
                    hessian_metric=(None if metric_hessian_bounds is None else (lambda C, lo=b[0], hi=b[1]: metric_hessian_bounds(lo, hi, C))),
                )["lower"]
                for b in boxes
            ]
        else:
            L_vals = [
                box_a_bound(b[3], b[4], b[5], w_t, b[2], reference_weights=b[6])["l_a"]
                for b in boxes
            ]
        lower_t = min(L_vals)
        if best_w is None or lower_t > best_lower:
            best_lower, best_w = lower_t, w_t
        if U_t < best_upper:
            best_upper = U_t
        thresh = f_t - eps if criterion == "D" else best_upper - eps
        marked = [i for i, lb in enumerate(L_vals) if lb < thresh]
        if not marked:
            return {"weights": best_w, "lower": float(best_lower), "upper": float(best_upper),
                    "boxes": len(boxes), "rounds": rnd, "reason": "certified"}
        if rnd == max_rounds:
            return {"weights": best_w, "lower": float(best_lower), "upper": float(best_upper),
                    "boxes": len(boxes), "rounds": rnd, "reason": "max_rounds"}
        if len(boxes) + len(marked) > max_boxes:
            return {"weights": best_w, "lower": float(best_lower), "upper": float(best_upper),
                    "boxes": len(boxes), "rounds": rnd, "reason": "max_boxes"}
        marked_set = set(marked)
        next_boxes = []
        for idx, b in enumerate(boxes):
            if idx not in marked_set:
                next_boxes.append(b)
            else:
                lo, hi = b[0], b[1]
                dim = int((hi - lo).argmax().item())
                mid = 0.5 * (lo[dim] + hi[dim])
                hi_l, lo_r = hi.clone(), lo.clone()
                hi_l[dim], lo_r[dim] = mid, mid
                next_boxes.append(make_box(lo, hi_l))
                next_boxes.append(make_box(lo_r, hi))
        boxes = next_boxes
    assert best_w is not None
    return {"weights": best_w, "lower": float(best_lower), "upper": float(best_upper),
            "boxes": len(boxes), "rounds": max_rounds, "reason": "max_rounds"}
