"""Minimax-regret and relative-efficiency robust A/I designs via mirror-prox (§210)."""

from collections.abc import Sequence

import torch

from .approximate import approximate_design


_ETA0 = 1.0
_ETA_MAX = float("inf")
_THETA = 1.5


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
    delta: float = 1e-8,
    steps: int = 20_000,
    tol: float = 1e-6,
) -> dict[str, torch.Tensor | float | int | str]:
    """Minimax-regret (additive) or relative-efficiency robust A/I design (§210).

    Float64 bounds (not interval certificates) on finite scenarios. The certified
    gap ``upper - lower`` bounds the distance to the unrestricted optimum and
    includes the delta-restriction cost, so ``tol`` must exceed that cost.
    """
    f_list = list(F)
    if not f_list or any(f.ndim != 2 or f.dtype != torch.float64 for f in f_list):
        raise ValueError("F must be a non-empty sequence of 2-D float64 tensors")
    n, s_cnt, dev = f_list[0].shape[0], len(f_list), f_list[0].device
    if any(f.shape[0] != n for f in f_list):
        raise ValueError("all F[s] must share the same N")
    if criterion not in ("A", "I") or objective not in ("relative", "additive"):
        raise ValueError("criterion must be 'A'/'I' and objective 'relative'/'additive'")
    if not (0.0 < delta < 1.0):
        raise ValueError("require 0 < delta < 1")

    if criterion == "I" and (
        B is None
        or len(B) != s_cnt
        or any(
            not isinstance(b, torch.Tensor)
            or b.ndim != 2
            or b.dtype != torch.float64
            or b.shape != (f.shape[1], f.shape[1])
            for b, f in zip(B, f_list)
        )
    ):
        raise ValueError("criterion='I' requires B[s] to be float64 (p_s, p_s) matrices matching F[s]")
    b_list = list(B) if criterion == "I" else [torch.eye(f.shape[1], dtype=torch.float64, device=dev) for f in f_list]  # type: ignore[arg-type]

    if opt_bounds is None:
        rows = []
        for s in range(s_cnt):
            res = approximate_design(
                f_list[s], criterion, B=(b_list[s] if criterion == "I" else None), tol=1e-12
            )
            u_s = -float(res["value"])
            rows.append([min(u_s, float(res["efficiency_bound"]) * u_s), u_s])
        bounds = torch.tensor(rows, dtype=torch.float64, device=dev)
    else:
        if opt_bounds.shape != (s_cnt, 2) or opt_bounds.dtype != torch.float64:
            raise ValueError("opt_bounds must be float64 of shape (S, 2)")
        bounds = opt_bounds.to(device=dev)
    l_b, u_b = bounds[:, 0], bounds[:, 1]
    if bool(torch.any(l_b > u_b)) or bool(torch.any(l_b <= 0.0)):
        raise ValueError("opt_bounds must satisfy 0 < L <= U")
    ref_l = torch.log(l_b) if objective == "relative" else l_b
    ref_u = torch.log(u_b) if objective == "relative" else u_b

    def _eval(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        phis, psis = [], []
        for fs, bs in zip(f_list, b_list):
            chol = torch.linalg.cholesky((fs * w[:, None]).T @ fs)
            phis.append(torch.diagonal(torch.cholesky_solve(bs, chol)).sum())
            minv_f = torch.cholesky_solve(fs.T, chol)
            psis.append((minv_f * (bs @ minv_f)).sum(dim=0))
        phi, psi = torch.stack(phis), torch.stack(psis)
        if objective == "relative":
            lp = torch.log(phi)
            return phi, 1.0 / phi, lp - ref_u, lp - ref_l, psi
        return phi, torch.ones_like(phi), phi - ref_u, phi - ref_l, psi

    def _cert(w_c: torch.Tensor, lam_c: torch.Tensor) -> tuple[float, float, float]:
        phi, c, g_lo, g_hi, psi = _eval(w_c)
        lb = float(torch.dot(lam_c, g_lo) - (lam_c @ (c[:, None] * psi)).max() + torch.dot(lam_c, c * phi))
        ub = float(g_hi.max())
        return lb, ub, ub - lb

    eps_w = delta / n
    w = torch.full((n,), 1.0 / n, dtype=torch.float64, device=dev)
    lam = torch.full((s_cnt,), 1.0 / s_cnt, dtype=torch.float64, device=dev)
    w_sum, lam_sum = torch.zeros_like(w), torch.zeros_like(lam)
    h_sum = torch.zeros_like(w)
    beta_sum = 0.0
    eta_sum, eta = 0.0, _ETA0
    tol_sum, halvings = 0.0, 0
    omega = float(torch.tensor(n * s_cnt, dtype=torch.float64).log())
    max_u = float(u_b.max())

    best_lb, best_ub, best_gap = _cert(w, lam)
    best_w, best_lam = w.clone(), lam.clone()
    reason, iters = "max_steps", 0

    for it in range(1, steps + 1):
        iters = it
        _, c_z, glo_z, ghi_z, psi_z = _eval(w)
        gw_z, gm_z = -(lam @ (c_z[:, None] * psi_z)), 0.5 * (glo_z + ghi_z)

        while True:
            w_y = _prox_w(w, gw_z, eta, eps_w)
            lam_y = torch.softmax(torch.log(lam.clamp_min(1e-300)) + eta * gm_z, dim=0)
            _, c_y, glo_y, ghi_y, psi_y = _eval(w_y)
            gw_y, gm_y = -(lam_y @ (c_y[:, None] * psi_y)), 0.5 * (glo_y + ghi_y)
            w_n = _prox_w(w, gw_y, eta, eps_w)
            lam_n = torch.softmax(torch.log(lam.clamp_min(1e-300)) + eta * gm_y, dim=0)
            lhs = eta * (torch.dot(gw_y - gw_z, w_y - w_n) + torch.dot(gm_z - gm_y, lam_y - lam_n))
            rhs = _kl(w_n, w_y) + _kl(w_y, w) + _kl(lam_n, lam_y) + _kl(lam_y, lam)
            rhs = float(rhs)
            slack = 1e-13 * max(1.0, rhs)
            if float(lhs) <= rhs + slack:
                w, lam = w_n, lam_n
                w_sum, lam_sum = w_sum + eta * w_y, lam_sum + eta * lam_y
                eta_sum += eta
                h_sum += eta * gw_y
                beta_sum += eta * float(torch.dot(lam_y, glo_y) - torch.dot(gw_y, w_y))
                tol_sum += slack
                eta = min(_ETA_MAX, _THETA * eta)
                break
            eta *= 0.5
            halvings += 1

        if it % 50 == 0 or it == steps:
            h = h_sum / eta_sum
            lb_restricted = beta_sum / eta_sum + float((1.0 - delta) * h.min() + delta * h.mean())
            for averaged, wc, lc in ((True, w_sum / eta_sum, lam_sum / eta_sum), (False, w, lam)):
                lb, ub, gap = _cert(wc, lc)
                if averaged:
                    restriction = -float(torch.tensor(-delta, dtype=torch.float64).log1p()) if objective == "relative" else delta / (1.0 - delta) * (ub + max_u)
                    lb = max(lb, lb_restricted - restriction)
                    gap = ub - lb
                if gap < best_gap:
                    best_lb, best_ub, best_gap = lb, ub, gap
                    best_w, best_lam = wc.clone(), lc.clone()
            if best_gap <= tol:
                reason = "converged"
                break

    return {
        "weights": best_w,
        "lam": best_lam,
        "upper": best_ub,
        "lower": best_lb,
        "gap": best_gap,
        "worst_efficiency_lower": float(torch.tensor(-best_ub, dtype=torch.float64).exp()) if objective == "relative" else float("nan"),
        "opt_bounds": bounds,
        "iterations": iters,
        "step_sum": eta_sum,
        "halvings": halvings,
        "rate_bound": (omega + tol_sum) / eta_sum if eta_sum else float("inf"),
        "reason": reason,
    }
