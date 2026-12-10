"""Minimax-regret and relative-efficiency robust A/I designs via mirror-prox (§210)."""

from collections.abc import Sequence

import torch

from .approximate import approximate_design


def _prox_w(w: torch.Tensor, grad: torch.Tensor, eta: float, eps_w: float) -> torch.Tensor:
    n = w.shape[0]
    log_a = torch.log(w.clamp_min(1e-300)) - eta * grad
    a = torch.exp(log_a - log_a.max())
    a_s, _ = torch.sort(a, descending=True)
    csum = torch.cumsum(a_s, dim=0)
    rem = 1.0 - eps_w * torch.arange(n - 1, -1, -1, dtype=w.dtype, device=w.device)
    c_cand = rem / csum
    idx = int(torch.nonzero(c_cand * a_s >= eps_w, as_tuple=False)[-1].item())
    return torch.clamp(c_cand[idx] * a, min=eps_w)


def _kl(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return (p * (torch.log(p.clamp_min(1e-300)) - torch.log(q.clamp_min(1e-300)))).sum().clamp_min(0.0)


def regret_robust_design(
    F: Sequence[torch.Tensor],
    criterion: str = "A",
    *,
    objective: str = "relative",
    B: Sequence[torch.Tensor] | None = None,
    opt_bounds: torch.Tensor | None = None,
    delta: float = 1e-3,
    steps: int = 20_000,
    tol: float = 1e-6,
) -> dict[str, torch.Tensor | float | int | str]:
    """Minimax-regret (additive) or relative-efficiency robust A/I design (§210).

    Float64 bounds, not interval certificates; finite scenarios only.
    """
    f_list = list(F)
    if not f_list or any(f.ndim != 2 or f.dtype != torch.float64 for f in f_list):
        raise ValueError("F must be a non-empty sequence of 2-D float64 tensors")
    n, s_cnt, dev = f_list[0].shape[0], len(f_list), f_list[0].device
    if any(f.shape[0] != n or f.device != dev for f in f_list):
        raise ValueError("all F[s] must share the same N and device")
    if criterion not in ("A", "I") or objective not in ("relative", "additive"):
        raise ValueError("criterion must be 'A'/'I' and objective 'relative'/'additive'")
    if not (0.0 < delta < 1.0) or steps < 1 or tol < 0.0:
        raise ValueError("require 0 < delta < 1, steps >= 1, tol >= 0")

    if criterion == "I":
        if B is None or len(B) != s_cnt:
            raise ValueError("criterion='I' requires B with len(B) == len(F)")
        b_list = list(B)
        for f, bm in zip(f_list, b_list):
            if bm.shape != (f.shape[1], f.shape[1]) or bm.dtype != torch.float64:
                raise ValueError("each B[s] must be float64 (p_s, p_s)")
    else:
        b_list = [torch.eye(f.shape[1], dtype=torch.float64, device=dev) for f in f_list]

    if opt_bounds is None:
        rows = []
        for s in range(s_cnt):
            res = approximate_design(
                f_list[s], criterion, B=(b_list[s] if criterion == "I" else None), tol=1e-12
            )
            u_s = -float(res["value"])
            l_s = min(u_s, float(res["efficiency_bound"]) * u_s)
            rows.append([l_s, u_s])
        bounds = torch.tensor(rows, dtype=torch.float64, device=dev)
    else:
        if opt_bounds.shape != (s_cnt, 2) or opt_bounds.dtype != torch.float64:
            raise ValueError("opt_bounds must be float64 of shape (S, 2)")
        bounds = opt_bounds.to(device=dev)
    l_b, u_b = bounds[:, 0], bounds[:, 1]
    if bool(torch.any(l_b > u_b)) or (objective == "relative" and bool(torch.any(l_b <= 0.0))) or bool(torch.any(l_b <= 0.0)):
        raise ValueError("opt_bounds must satisfy 0 < L <= U")

    log_l = torch.log(l_b) if objective == "relative" else l_b
    log_u = torch.log(u_b) if objective == "relative" else u_b

    def _eval(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        phis, cs, g_lo, g_hi, psis = [], [], [], [], []
        for s in range(s_cnt):
            fs, bs = f_list[s], b_list[s]
            chol = torch.linalg.cholesky((fs * w[:, None]).T @ fs)
            phi_s = torch.diagonal(torch.cholesky_solve(bs, chol)).sum()
            minv_f = torch.cholesky_solve(fs.T, chol)
            psi_s = (minv_f * (bs @ minv_f)).sum(dim=0)
            phis.append(phi_s)
            psis.append(psi_s)
            if objective == "relative":
                cs.append(1.0 / phi_s)
                lp = torch.log(phi_s)
                g_lo.append(lp - log_u[s])
                g_hi.append(lp - log_l[s])
            else:
                cs.append(torch.ones((), dtype=torch.float64, device=dev))
                g_lo.append(phi_s - u_b[s])
                g_hi.append(phi_s - l_b[s])
        return torch.stack(phis), torch.stack(cs), torch.stack(g_lo), torch.stack(g_hi), torch.stack(psis)

    def _cert(w_c: torch.Tensor, lam_c: torch.Tensor) -> tuple[float, float, float]:
        phi, c, g_lo, g_hi, psi = _eval(w_c)
        lb = float(torch.dot(lam_c, g_lo) - (lam_c @ (c[:, None] * psi)).max() + torch.dot(lam_c, c * phi))
        ub = float(g_hi.max())
        return lb, ub, ub - lb

    eps_w = min(delta, 0.01 * tol if tol > 0.0 else delta) / n
    w = torch.full((n,), 1.0 / n, dtype=torch.float64, device=dev)
    lam = torch.full((s_cnt,), 1.0 / s_cnt, dtype=torch.float64, device=dev)
    w_sum = torch.zeros_like(w)
    lam_sum = torch.zeros_like(lam)
    eta_sum, eta = 0.0, 1.0

    best_lb, best_ub, best_gap = _cert(w, lam)
    best_w, best_lam = w.clone(), lam.clone()
    reason = "max_steps"
    iters = 0

    for it in range(1, steps + 1):
        iters = it
        _, c_z, glo_z, ghi_z, psi_z = _eval(w)
        gw_z = -(lam @ (c_z[:, None] * psi_z))
        gm_z = 0.5 * (glo_z + ghi_z)

        while True:
            w_y = _prox_w(w, gw_z, eta, eps_w)
            lam_y = torch.softmax(torch.log(lam.clamp_min(1e-300)) + eta * gm_z, dim=0)
            _, c_y, glo_y, ghi_y, psi_y = _eval(w_y)
            gw_y = -(lam_y @ (c_y[:, None] * psi_y))
            gm_y = 0.5 * (glo_y + ghi_y)
            w_n = _prox_w(w, gw_y, eta, eps_w)
            lam_n = torch.softmax(torch.log(lam.clamp_min(1e-300)) + eta * gm_y, dim=0)
            lhs = eta * (torch.dot(gw_y - gw_z, w_y - w_n) + torch.dot(gm_z - gm_y, lam_y - lam_n))
            rhs = _kl(w_n, w_y) + _kl(w_y, w) + _kl(lam_n, lam_y) + _kl(lam_y, lam)
            if float(lhs) <= float(rhs) + 1e-15 or eta < 1e-12:
                w, lam = w_n, lam_n
                w_sum = w_sum + eta * w_y
                lam_sum = lam_sum + eta * lam_y
                eta_sum += eta
                eta *= 1.1
                break
            eta *= 0.5

        if it % 50 == 0 or it == steps:
            for wc, lc in ((w_sum / eta_sum, lam_sum / eta_sum), (w, lam)):
                lb, ub, gap = _cert(wc, lc)
                if gap < best_gap:
                    best_lb, best_ub, best_gap = lb, ub, gap
                    best_w, best_lam = wc.clone(), lc.clone()
            if best_gap <= tol:
                reason = "converged"
                break

    worst_eff = (
        float(torch.exp(torch.tensor(-best_ub, dtype=torch.float64)))
        if objective == "relative"
        else float("nan")
    )
    return {
        "weights": best_w,
        "lam": best_lam,
        "upper": best_ub,
        "lower": best_lb,
        "gap": best_gap,
        "worst_efficiency_lower": worst_eff,
        "opt_bounds": bounds,
        "iterations": iters,
        "reason": reason,
    }
