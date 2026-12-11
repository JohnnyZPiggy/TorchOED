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


def wasserstein_robust_design(F: torch.Tensor, logdet_opt: torch.Tensor, pi: torch.Tensor,
                              cost: torch.Tensor, eps: float, *, delta: float = 1e-3,
                              iters: int = 20_000, step: float | None = None) -> dict[str, torch.Tensor | float | int]:
    """1-Wasserstein DRO D-efficiency by §212 (b) projected supergradient ascent and (c) certificate."""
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
