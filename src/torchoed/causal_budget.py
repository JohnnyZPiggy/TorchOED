"""Budgeted causal intervention allocation and exact discrete graph information (P16 gate §273)."""
from collections.abc import Callable
import itertools
import torch
from .causal import _away_step_fw, _build_node_blocks, _eval_allocation, _eval_effect, _pairwise_divergences

_D = torch.float64
_Objective = Callable[[torch.Tensor], tuple[float, torch.Tensor]]


def parameter_objective(moments: list[list[torch.Tensor]], targets: list[tuple[int, ...]],
                        sigma: torch.Tensor, tau: float = 1.0) -> _Objective:
    """Return concave parameter-learning surrogate F(n) -> (value, grad) (§265, §273)."""
    blocks, inv_tau2 = _build_node_blocks(moments, targets, 1, sigma)[0], 1.0 / (float(tau) ** 2)
    return lambda n: _eval_allocation(n, blocks, inv_tau2)[:2]


def effect_objective(moments: list[list[torch.Tensor]], targets: list[tuple[int, ...]],
                     sigma: torch.Tensor, Q: list[torch.Tensor], tau: float = 1.0) -> _Objective:
    """Return concave negative effect-variance surrogate F(n) -> (value, grad) (§268, §273)."""
    blocks, inv_tau2 = _build_node_blocks(moments, targets, 1, sigma)[0], 1.0 / (float(tau) ** 2)
    active_Q = [Q[j] for j in range(sigma.shape[0]) if int(moments[0][j].shape[0]) > 0]
    return lambda n: (lambda v, b, _: (-v, b))(*_eval_effect(n, blocks, active_Q, inv_tau2))


def graph_objective(covs: list[list[torch.Tensor]], prior: torch.Tensor) -> _Objective:
    """Return concave Bhattacharyya graph-information surrogate F(n) -> (value, grad) (§267, §273)."""
    _, c_t = _pairwise_divergences(covs, 0.5)
    log_pi = prior.log()
    def _eval(n: torch.Tensor) -> tuple[float, torch.Tensor]:
        z = -torch.einsum("klt,t->kl", c_t, n) + log_pi[None, :]
        return -(prior * torch.logsumexp(z, dim=1)).sum().item(), torch.einsum("k,kl,klt->t", prior, torch.softmax(z, dim=1), c_t)
    return _eval


def budgeted_allocation(objective: _Objective, costs: torch.Tensor, budget: float, *, tol: float = 1e-10,
                        max_iter: int = 10_000) -> dict[str, torch.Tensor | float | int | bool]:
    """Solve budgeted relaxation and rounded integer counts; loss bounds the distance to the best integer allocation for the chosen surrogate, float64, not outward-rounded."""
    c = torch.as_tensor(costs, dtype=_D)
    if (c.ndim != 1 or c.numel() < 1 or not bool(torch.isfinite(c).all()) or bool((c <= 0.0).any())
            or isinstance(budget, bool) or not isinstance(budget, (int, float))
            or budget != budget or budget == float("inf") or budget <= 0.0 or float(budget) < float(c.min().item())):
        raise ValueError("costs and budget must be finite positive with budget >= min(costs)")
    K, sc = c.shape[0], float(budget) / c
    ev = lambda xi: (lambda v, g: (v, g * sc))(*objective(xi * sc))
    line = lambda xi, d: (lambda t: float((ev(xi + t * d)[1] * d).sum().item()))
    xi, val, _, gap, it = _away_step_fw(K, c.device, ev, line, tol, max_iter)
    n = xi * sc
    supp = n > 1e-9 * n.max()
    B = float(c[supp].sum().item())
    starts = [torch.floor(n + 1e-12) * supp]
    if B < float(budget):
        starts.append(torch.ceil((1.0 - B / float(budget)) * n - 1e-12).clamp_min(0.0) * supp)
    eye, best = torch.eye(K, dtype=_D, device=c.device), None
    for k in starts:
        while True:
            left = float(budget) - float((c @ k).item())
            fit = [t for t in range(K) if float(c[t].item()) <= left + 1e-12]
            if not fit:
                break
            base = objective(k)[0]
            j = max(range(len(fit)), key=lambda i: (objective(k + eye[fit[i]])[0] - base) / float(c[fit[i]].item()))
            k = k.clone(); k[fit[j]] += 1.0
        v = float(objective(k)[0])
        if best is None or v > best[0]:
            best = (v, k)
    v, k = best  # type: ignore[misc]
    return {"relaxed_counts": n, "relaxed_value": float(val), "gap": float(gap), "counts": k.to(torch.int64),
            "value": v, "loss": max(0.0, float(val) + float(gap) - v), "cost": float((c @ k).item()),
            "iterations": it, "converged": bool(gap <= tol)}


def discrete_graph_information(tables: list[list[torch.Tensor]], prior: torch.Tensor, counts: torch.Tensor) -> float:
    """Exact mutual information I(G; D) for finite-valued discrete DAGs (§273 (e))."""
    pi, cnts, K = torch.as_tensor(prior, dtype=_D), [int(x) for x in torch.as_tensor(counts).tolist()], len(tables)
    total = 1
    for t, nt in enumerate(cnts):
        if nt < 0:
            raise ValueError("counts must be nonnegative")
        ot, c_num = int(torch.as_tensor(tables[0][t], dtype=_D).numel()), 1
        for i in range(1, ot):
            c_num = c_num * (nt + i) // i
        total *= c_num
        if total > 1_000_000:
            raise ValueError("count-vector enumeration exceeds 10^6 terms")
    log_pi = pi.log()
    log_w, log_a = torch.zeros((1,), dtype=_D, device=pi.device), log_pi[:, None]
    for t, nt in enumerate(cnts):
        if nt == 0:
            continue
        p_kt = torch.stack([torch.as_tensor(tables[k][t], dtype=_D, device=pi.device) for k in range(K)], dim=0)
        ot = p_kt.shape[1]
        H = torch.tensor([[b - a - 1 for a, b in zip((-1, *comb), (*comb, nt + ot - 1))]
                          for comb in itertools.combinations(range(nt + ot - 1), ot - 1)], dtype=_D, device=pi.device)
        lw_t = torch.lgamma(torch.tensor(nt + 1.0, dtype=_D, device=pi.device)) - torch.lgamma(H + 1.0).sum(dim=1)
        pos_p = p_kt > 0.0
        la_t = torch.where(pos_p, p_kt.clamp_min(1e-300).log(), 0.0) @ H.T
        la_t = torch.where((~pos_p).to(_D) @ (H > 0.0).to(_D).T > 0.0, -float("inf"), la_t)
        log_w = (log_w[:, None] + lw_t[None, :]).reshape(-1)
        log_a = (log_a[:, :, None] + la_t[:, None, :]).reshape(K, -1)
    log_m = torch.logsumexp(log_a, dim=0)
    terms = torch.where(torch.isfinite(log_a), torch.exp(log_w[None, :] + log_a) * (log_a - log_pi[:, None] - log_m[None, :]), 0.0)
    return float(terms.sum().item())
