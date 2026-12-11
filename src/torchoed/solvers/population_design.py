"""D-optimal population PK/PD sampling design over candidate schedules (§207 (b), §211 (c)-(d))."""

from collections.abc import Callable
import itertools

import torch

from ..operators.population import population_fim


def population_design(
    model: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    time_grid: torch.Tensor,
    n_samples: int,
    beta: torch.Tensor,
    omega2: torch.Tensor,
    *,
    sigma_add2: float = 0.0,
    sigma_prop2: float = 0.0,
    residual: str = "additive",
    reduced: bool = True,
    tol: float = 1e-6,
    max_iter: int = 20_000,
) -> dict[str, torch.Tensor | float | int]:
    """D-optimal population sampling design over n_samples-subsets of time_grid (§207 (b)).

    Maximizes ``log det M(w)`` where ``M(w) = sum_g w_g I_g`` via the monotone
    multiplicative rule ``w_g <- w_g tr(M^{-1} I_g) / p`` (§211 (c)-(d)).
    For ``N`` independent individuals, the population FIM is ``N * M`` (§207 (b)).
    """
    if (
        not isinstance(time_grid, torch.Tensor)
        or time_grid.ndim != 1
        or time_grid.dtype != torch.float64
        or time_grid.numel() < 1
        or not bool(torch.isfinite(time_grid).all())
    ):
        raise ValueError("time_grid must be a non-empty finite 1-D float64 tensor")
    t_sorted = torch.sort(time_grid).values
    if t_sorted.numel() > 1 and bool((t_sorted[1:] == t_sorted[:-1]).any()):
        raise ValueError("time_grid must have distinct values")
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 1 or n_samples > int(t_sorted.numel()):
        raise ValueError("n_samples must be an int with 1 <= n_samples <= len(time_grid)")

    combos = list(itertools.combinations(range(int(t_sorted.numel())), n_samples))
    schedules = torch.stack([t_sorted[list(c)] for c in combos])
    fims = torch.stack(
        [
            population_fim(
                model,
                schedules[g],
                beta,
                omega2,
                sigma_add2=sigma_add2,
                sigma_prop2=sigma_prop2,
                residual=residual,
                reduced=reduced,
            )
            for g in range(len(combos))
        ]
    )
    g_cnt, p = fims.shape[0], fims.shape[1]
    w = torch.full((g_cnt,), 1.0 / g_cnt, dtype=torch.float64, device=fims.device)

    m_mat = torch.einsum("g,gij->ij", w, fims)
    m_mat = 0.5 * (m_mat + m_mat.T)
    chol, info = torch.linalg.cholesky_ex(m_mat)
    if int(info.item()) != 0:
        raise ValueError("candidate schedules do not identify all parameters")

    m_inv = torch.cholesky_inverse(chol)
    d = torch.einsum("ij,gji->g", m_inv, fims)
    eff = float(p / float(d.max().item()))
    iters = 0
    for it in range(1, max_iter + 1):
        if eff >= 1.0 - tol:
            break
        w = w * (d / float(p))
        w = w / w.sum()
        m_mat = torch.einsum("g,gij->ij", w, fims)
        m_mat = 0.5 * (m_mat + m_mat.T)
        chol = torch.linalg.cholesky(m_mat)
        m_inv = torch.cholesky_inverse(chol)
        d = torch.einsum("ij,gji->g", m_inv, fims)
        eff = float(p / float(d.max().item()))
        iters = it

    val = float(2.0 * torch.diagonal(chol).log().sum().item())
    sup = torch.nonzero(w > 1e-6, as_tuple=False).flatten()
    support = sup[torch.argsort(w[sup], descending=True)]
    return {
        "weights": w,
        "schedules": schedules,
        "information": m_mat,
        "value": val,
        "efficiency_bound": eff,
        "iterations": iters,
        "support": support,
    }
