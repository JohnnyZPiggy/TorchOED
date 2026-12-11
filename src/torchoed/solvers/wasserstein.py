"""1-Wasserstein distributionally robust D-optimal design over finite scenarios (§212)."""
import torch

from ..operators.projections import _project_simplex


def wasserstein_nature(
    ell: torch.Tensor, pi: torch.Tensor, cost: torch.Tensor, eps: float
) -> dict[str, torch.Tensor | float]:
    """Exact §212 (a) 1-Wasserstein worst-case nature problem."""
    if ell.ndim != 1 or ell.numel() < 1:
        raise ValueError("ell must be a non-empty 1D tensor")
    S = ell.numel()
    if pi.shape != (S,) or cost.shape != (S, S):
        raise ValueError("pi must have shape (S,) and cost must have shape (S, S)")
    if bool((pi < 0).any()) or abs(float(pi.sum().item()) - 1.0) > 1e-12:
        raise ValueError("pi must be non-negative and sum to 1")
    if bool((cost < 0).any()) or bool((cost.diagonal() != 0).any()):
        raise ValueError("cost must be non-negative with zero diagonal")
    if eps != eps or eps < 0.0:
        raise ValueError("eps must be >= 0")

    if eps == float("inf"):
        lam = 0.0
    else:
        diff_c = cost[:, None, :] - cost[:, :, None]
        diff_ell = (ell[None, :, None] - ell[None, None, :]).expand_as(diff_c)
        mask = diff_c > 0
        ratios = diff_ell[mask] / diff_c[mask]
        lams = torch.unique(torch.cat([ell.new_zeros(1), ratios[ratios >= 0]]))
        vals = ell[None, None, :] + lams[:, None, None] * cost[None, :, :]
        dual = -lams * eps + (pi[None, :] * vals.min(dim=-1).values).sum(dim=-1)
        lam = float(lams[int(torch.argmax(dual).item())].item())

    v = ell[None, :] + lam * cost
    v_min = v.min(dim=-1, keepdim=True).values
    scale = max(1.0, float(ell.abs().max().item()) + lam * float(cost.max().item()))
    tie = (v - v_min) <= 1e-12 * scale
    s_min = torch.where(tie, cost, cost.new_full((), float("inf"))).argmin(dim=-1)
    s_max = torch.where(tie, cost, cost.new_full((), -1.0)).argmax(dim=-1)
    rows = torch.arange(S, device=ell.device)
    c_min = float((pi * cost[rows, s_min]).sum().item())
    c_max = float((pi * cost[rows, s_max]).sum().item())
    theta = 0.0 if (lam == 0.0 or c_max <= c_min) else max(0.0, min(1.0, (eps - c_min) / (c_max - c_min)))

    gamma = ell.new_zeros((S, S))
    gamma.scatter_add_(1, s_min[:, None], ((1.0 - theta) * pi)[:, None])
    gamma.scatter_add_(1, s_max[:, None], (theta * pi)[:, None])
    Q = gamma.sum(dim=0)
    return {"value": float((Q * ell).sum().item()), "Q": Q, "gamma": gamma, "lam": lam,
            "transport_cost": float((gamma * cost).sum().item())}


def _scenario_stats(F: torch.Tensor, w: torch.Tensor, logdet_opt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    p = F.shape[-1]
    L = torch.linalg.cholesky((F * w[:, None]).transpose(-1, -2) @ F)
    ell = (2.0 * L.diagonal(dim1=-2, dim2=-1).log().sum(-1) - logdet_opt) / p
    Z = torch.linalg.solve_triangular(L, F.transpose(-1, -2), upper=False)
    return ell, (Z * Z).sum(-2) / p


def _w_entropic_prox(w: torch.Tensor, a: torch.Tensor, delta: float) -> torch.Tensor:
    N = w.numel()
    floor = delta / N
    log_q = torch.log(w) - a
    q = torch.exp(log_q - log_q.max())
    q_s = torch.sort(q, descending=True).values
    cs = torch.cumsum(q_s, dim=0)
    rem = 1.0 - (N - torch.arange(1, N + 1, dtype=w.dtype, device=w.device)) * floor
    tau_cand = rem / cs
    k_star = int((tau_cand * q_s > floor).sum().item())
    return torch.clamp(tau_cand[max(k_star, 1) - 1] * q, min=floor)


_MP_ETA_MAX = 1.0
_MP_THETA = 1.5
_MP_ETA0 = 1.0


def _bregman_div(w1: torch.Tensor, g1: torch.Tensor, w2: torch.Tensor, g2: torch.Tensor) -> float:
    dw = (torch.xlogy(w1, w1) - torch.xlogy(w1, w2)).sum()
    dg = (torch.xlogy(g1, g1) - torch.xlogy(g1, g2)).sum()
    return float((dw + dg).item())


def _gamma_entropic_prox(
    gamma: torch.Tensor,
    a_v: torch.Tensor,
    pi_a: torch.Tensor,
    cost_a: torch.Tensor,
    kept: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    log_b = torch.where(kept, torch.log(gamma.clamp_min(1e-300)) - a_v[None, :], gamma.new_full((), -float("inf")))

    def _u(lam: float) -> torch.Tensor:
        return pi_a[:, None] * torch.softmax(log_b - lam * cost_a, dim=-1)

    u0 = _u(0.0)
    if eps == 0.0 or eps == float("inf") or float((u0 * cost_a).sum().item()) <= eps:
        return u0
    lo, hi = 0.0, 1.0
    while float((_u(hi) * cost_a).sum().item()) > eps and hi < 1e300:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if float((_u(mid) * cost_a).sum().item()) > eps:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-15 * max(1.0, hi):
            break
    return _u(hi)


def _mirror_prox_design(
    F: torch.Tensor,
    logdet_opt: torch.Tensor,
    pi: torch.Tensor,
    cost: torch.Tensor,
    eps: float,
    delta: float,
    iters: int,
    step: float | None,
    a_min: float,
) -> dict[str, torch.Tensor | float | int]:
    S, N, p = F.shape
    wasserstein_nature(F.new_zeros((S,)), pi, cost, eps)
    active = pi > 0
    pi_a, cost_a = pi[active], cost[active]
    kept = (cost_a == 0.0) if eps == 0.0 else torch.ones_like(cost_a, dtype=torch.bool)
    c_avg = float((pi_a[:, None] * cost_a).sum().item()) / S
    rho = 0.0 if eps == 0.0 else (1.0 if (eps == float("inf") or c_avg == 0.0) else min(1.0, eps / (2.0 * c_avg)))
    eye_a = torch.eye(S, dtype=F.dtype, device=F.device)[active]
    gamma = (1.0 - rho) * (pi_a[:, None] * eye_a) + rho * (pi_a[:, None] / S)
    w = F.new_full((N,), 1.0 / N)
    min_row = torch.where(kept, gamma, gamma.new_full((), float("inf"))).min(dim=-1).values
    omega = float(torch.log(torch.tensor(float(N), dtype=F.dtype)).item()) + float((pi_a * torch.log(pi_a / min_row)).sum().item())

    w_sum, gamma_sum = F.new_zeros((N,)), torch.zeros_like(gamma)
    fw_sum, v_sum, inner_sum = F.new_zeros((N,)), F.new_zeros((S,)), 0.0
    halvings = 0
    if step is None:
        eta_prev, step_sum, tol_sum = _MP_ETA0 / _MP_THETA, 0.0, 0.0
        for _ in range(iters):
            v_z, d_z = _scenario_stats(F, w, logdet_opt)
            fw_z = -(gamma.sum(dim=0) @ d_z)
            eta = min(_MP_ETA_MAX, _MP_THETA * eta_prev)
            while True:
                w_y = _w_entropic_prox(w, eta * fw_z, delta)
                gamma_y = _gamma_entropic_prox(gamma, eta * v_z, pi_a, cost_a, kept, eps)
                v_y, d_y = _scenario_stats(F, w_y, logdet_opt)
                Q_y = gamma_y.sum(dim=0)
                fw_y = -(Q_y @ d_y)
                w_b = _w_entropic_prox(w, eta * fw_y, delta)
                gamma_b = _gamma_entropic_prox(gamma, eta * v_y, pi_a, cost_a, kept, eps)
                lhs = eta * float(((fw_y - fw_z) * (w_y - w_b)).sum().item() + ((v_y - v_z) * (Q_y - gamma_b.sum(dim=0))).sum().item())
                div = _bregman_div(w_y, gamma_y, w, gamma) + _bregman_div(w_b, gamma_b, w_y, gamma_y)
                tol_k = 1e-13 * max(1.0, div)
                if lhs <= div + tol_k:
                    break
                eta *= 0.5
                halvings += 1
            eta_prev = eta
            step_sum += eta
            tol_sum += tol_k
            w_sum += eta * w_y
            gamma_sum += eta * gamma_y
            fw_sum += eta * fw_y
            v_sum += eta * v_y
            inner_sum += eta * float((fw_y * w_y).sum().item() + (Q_y * v_y).sum().item())
            w, gamma = w_b, gamma_b
        denom, rate_bound = step_sum, (omega + tol_sum) / step_sum
    else:
        eta = float(step)
        for _ in range(iters):
            v_z, d_z = _scenario_stats(F, w, logdet_opt)
            fw_z = -(gamma.sum(dim=0) @ d_z)
            w_y = _w_entropic_prox(w, eta * fw_z, delta)
            gamma_y = _gamma_entropic_prox(gamma, eta * v_z, pi_a, cost_a, kept, eps)

            v_y, d_y = _scenario_stats(F, w_y, logdet_opt)
            Q_y = gamma_y.sum(dim=0)
            fw_y = -(Q_y @ d_y)
            w_sum += w_y
            gamma_sum += gamma_y
            fw_sum += fw_y
            v_sum += v_y
            inner_sum += float((fw_y * w_y).sum().item() + (Q_y * v_y).sum().item())

            w = _w_entropic_prox(w, eta * fw_y, delta)
            gamma = _gamma_entropic_prox(gamma, eta * v_y, pi_a, cost_a, kept, eps)
        denom, step_sum, rate_bound = float(iters), iters * eta, omega / (iters * eta)

    w_bar, Q_bar = w_sum / denom, (gamma_sum / denom).sum(dim=0)
    fw_bar, v_bar = fw_sum / denom, v_sum / denom
    v_b, d_b = _scenario_stats(F, w_bar, logdet_opt)
    nat_b = wasserstein_nature(v_b, pi, cost, eps)
    lower, Q_star = float(nat_b["value"]), nat_b["Q"]
    g = Q_bar @ d_b
    upper1 = float((Q_bar * v_b).sum().item()) + delta * float(g.mean().item()) + (1.0 - delta) * float(g.max().item()) - float((g * w_bar).sum().item())
    min_w = delta * float(fw_bar.mean().item()) + (1.0 - delta) * float(fw_bar.min().item())
    min_gamma = float(wasserstein_nature(v_bar, pi, cost, eps)["value"])
    gap_bound = inner_sum / denom - (min_w + min_gamma)
    return {
        "weights": w_bar, "value": lower, "upper": min(upper1, lower + gap_bound),
        "Q": Q_star, "Q_bar": Q_bar, "iterations": iters, "gap_bound": gap_bound,
        "step_sum": step_sum, "halvings": halvings, "rate_bound": rate_bound,
    }


def wasserstein_robust_design(F: torch.Tensor, logdet_opt: torch.Tensor, pi: torch.Tensor,
                              cost: torch.Tensor, eps: float, *, delta: float = 1e-3,
                              iters: int = 20_000, step: float | None = None,
                              method: str = "supergradient") -> dict[str, torch.Tensor | float | int]:
    """1-Wasserstein DRO D-efficiency by §212 supergradient or §225/§227 mirror-prox with certified duality gap.

    For ``method="mirror_prox"`` (§225, §227), ``step=None`` uses the §227 adaptive backtracking rule;
    the returned step-weighted lower/upper/gap certificates are valid for any positive steps.
    """
    if method not in ("supergradient", "mirror_prox"):
        raise ValueError("method must be 'supergradient' or 'mirror_prox'")
    if F.ndim != 3 or F.dtype != torch.float64 or min(F.shape) < 1:
        raise ValueError("F must be a non-empty float64 (S, N, p) tensor")
    S, N, p = F.shape
    if logdet_opt.shape != (S,):
        raise ValueError("logdet_opt must have shape (S,)")
    if not (0.0 < delta < 1.0) or iters < 1 or (step is not None and step <= 0.0):
        raise ValueError("require 0 < delta < 1, iters >= 1, and positive step if given")

    u = F.new_full((N,), 1.0 / N)
    a = float(torch.linalg.eigvalsh((F * u[:, None]).transpose(-1, -2) @ F).min().item())
    if a <= 0.0:
        raise ValueError("each scenario's candidate rows must span R^p")
    if method == "mirror_prox":
        return _mirror_prox_design(F, logdet_opt, pi, cost, eps, delta, iters, step, a)
    if step is None:
        G = (N ** 0.5) * float((F * F).sum(-1).max().item()) / (p * delta * a)
        eta = (2.0 ** 0.5) / (G * (iters ** 0.5))
    else:
        eta = float(step)

    w, w_sum, Q_sum = u.clone(), F.new_zeros((N,)), F.new_zeros((S,))
    for _ in range(iters):
        ell, d_p = _scenario_stats(F, w, logdet_opt)
        Q_k = wasserstein_nature(ell, pi, cost, eps)["Q"]
        w_sum += w
        Q_sum += Q_k
        z = w + eta * (Q_k @ d_p)
        w = (1.0 - delta) * _project_simplex((z - delta / N) / (1.0 - delta)) + delta / N

    w_bar, Q_bar = w_sum / iters, Q_sum / iters
    ell_b, d_p_b = _scenario_stats(F, w_bar, logdet_opt)
    nat_b = wasserstein_nature(ell_b, pi, cost, eps)
    Q_star = nat_b["Q"]
    u_star = float((Q_star * ell_b).sum().item() + (Q_star @ d_p_b).max().item() - 1.0)
    u_bar = float((Q_bar * ell_b).sum().item() + (Q_bar @ d_p_b).max().item() - 1.0)
    return {"weights": w_bar, "value": nat_b["value"], "upper": min(u_star, u_bar),
            "Q": Q_star, "Q_bar": Q_bar, "iterations": iters}
