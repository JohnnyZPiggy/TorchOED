"""First-order (FO) population Fisher information for PK/PD sampling designs (§207)."""

from collections.abc import Callable

import torch
import torch.nn.functional as F

_RESIDUALS = ("additive", "proportional", "combined")


def _jac(fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    out = torch.autograd.functional.jacobian(fn, x, create_graph=True)
    assert isinstance(out, torch.Tensor)
    return out


def population_fim(
    model: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    times: torch.Tensor,
    beta: torch.Tensor,
    omega2: torch.Tensor,
    *,
    sigma_add2: float = 0.0,
    sigma_prop2: float = 0.0,
    residual: str = "additive",
    reduced: bool = True,
) -> torch.Tensor:
    """First-order (FO) population FIM for one individual (§207; FO only, no FOCE).

    Parameter ordering ``Psi = (beta, omega2, residual_variances)``. Population FIM
    over groups with proportions ``w_g`` and ``N`` individuals is ``N * sum_g w_g I_g``
    (§207 (b)). ``model(times, beta, b)`` must be differentiable in all three arguments.
    """
    for name, t in (("times", times), ("beta", beta), ("omega2", omega2)):
        if not isinstance(t, torch.Tensor) or t.ndim != 1 or t.dtype != torch.float64:
            raise ValueError(f"{name} must be a 1-D float64 tensor")
    if bool(torch.any(omega2 <= 0)):
        raise ValueError("omega2 must be positive")
    if residual not in _RESIDUALS:
        raise ValueError(f"unknown residual {residual!r}")
    if sigma_add2 < 0.0 or sigma_prop2 < 0.0:
        raise ValueError("residual variances must be non-negative")
    if residual in ("additive", "combined") and sigma_add2 <= 0.0:
        raise ValueError("sigma_add2 must be > 0")
    if residual in ("proportional", "combined") and sigma_prop2 <= 0.0:
        raise ValueError("sigma_prop2 must be > 0")

    n = times.shape[0]
    b0 = torch.zeros_like(omega2)
    mu = model(times, beta, b0)
    if mu.shape != (n,):
        raise ValueError(f"model output shape {tuple(mu.shape)} != ({n},)")

    eye = torch.eye(n, dtype=torch.float64, device=times.device)
    j_beta = _jac(lambda bet: model(times, bet, b0), beta)
    l_mat = _jac(lambda b: model(times, beta, b), b0)
    v_mat = (l_mat * omega2) @ l_mat.T + torch.diag(sigma_add2 + sigma_prop2 * mu.square())
    p_mat = torch.cholesky_solve(eye, torch.linalg.cholesky(v_mat))

    d_var_list = [l_mat[:, a : a + 1] @ l_mat[:, a : a + 1].T for a in range(omega2.shape[0])]
    if residual in ("additive", "combined"):
        d_var_list.append(eye)
    if residual in ("proportional", "combined"):
        d_var_list.append(torch.diag(mu.square()))
    d_var = torch.stack(d_var_list, dim=0)

    a_mean = j_beta.T @ p_mat @ j_beta
    if reduced:
        pd = p_mat @ d_var
        return torch.block_diag(a_mean, 0.5 * torch.einsum("kij,lji->kl", pd, pd))

    def _cov(bet: torch.Tensor) -> torch.Tensor:
        mu_b = model(times, bet, b0)
        l_b = _jac(lambda b: model(times, bet, b), b0)
        return (l_b * omega2) @ l_b.T + torch.diag(sigma_add2 + sigma_prop2 * mu_b.square())

    dv_dbeta = _jac(_cov, beta).permute(2, 0, 1)
    pd_all = p_mat @ torch.cat([dv_dbeta, d_var], dim=0)
    m_var = d_var.shape[0]
    return F.pad(a_mean, (0, m_var, 0, m_var)) + 0.5 * torch.einsum("kij,lji->kl", pd_all, pd_all)
