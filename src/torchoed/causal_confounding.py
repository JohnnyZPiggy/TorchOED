"""Hidden confounding with known error covariance: coupled information and effect objective (P16 gate §277)."""
from collections.abc import Callable
import torch
from .causal import _eval_effect, total_effect_gradient

_D = torch.float64
_Objective = Callable[[torch.Tensor], tuple[float, torch.Tensor]]


def _check_spd(omega: torch.Tensor) -> torch.Tensor:
    om = torch.as_tensor(omega, dtype=_D)
    if (om.ndim != 2 or om.shape[0] != om.shape[1] or not bool(torch.isfinite(om).all())
            or not bool(torch.allclose(om, om.T, atol=1e-12, rtol=0.0))
            or int(torch.linalg.cholesky_ex(om)[1].item()) != 0):
        raise ValueError("omega must be finite symmetric positive definite")
    return om


def confounded_information(B: torch.Tensor, parents: torch.Tensor, targets: list[tuple[int, ...]],
                           omega: torch.Tensor, s: float = 1.0) -> torch.Tensor:
    """Coupled per-unit edge Fisher information I_T (K, E, E) for known error covariance Ω (§277 (a)).

    Ω is known; local in B; first-order variance of the effect; not valid for an estimated Ω (§277 (b)).
    """
    om = _check_spd(omega)
    Bm = torch.as_tensor(B, dtype=_D, device=om.device)
    q, edges = Bm.shape[0], torch.nonzero(torch.as_tensor(parents, dtype=torch.bool, device=om.device))
    j, i, out = edges[:, 0], edges[:, 1], []
    eye_q = torch.eye(q, dtype=_D, device=om.device)
    for T in targets:
        t_list = list(T)
        u = torch.tensor([k for k in range(q) if k not in T], dtype=torch.int64, device=om.device)
        B_t, Dm, K = Bm.clone(), torch.zeros_like(om), torch.zeros_like(om)
        if t_list:
            B_t[t_list] = 0.0
            Dm[t_list, t_list] = float(s) ** 2
        if u.numel() > 0:
            om_u = om[u[:, None], u]
            Dm[u[:, None], u] = om_u
            K[u[:, None], u] = torch.linalg.inv(om_u)
        inv = torch.linalg.inv(eye_q - B_t)
        out.append(K[j[:, None], j] * (inv @ Dm @ inv.T)[i[:, None], i])
    return torch.stack(out)


def confounded_effect_objective(B: torch.Tensor, parents: torch.Tensor, targets: list[tuple[int, ...]],
                                omega: torch.Tensor, source: int, target: int, *,
                                tau: float = 1.0, s: float = 1.0) -> _Objective:
    """Concave negative effect-variance objective F(n) -> (-v(n), grad) for known Ω (§277 (b)).

    Ω is known; local in B; first-order variance of the effect; not valid for an estimated Ω (§277 (b)).
    """
    info = confounded_information(B, parents, targets, omega, s=s)
    c_parts = total_effect_gradient(B, parents, source, target)[1]
    c = torch.cat(c_parts) if c_parts else torch.zeros((0,), dtype=_D, device=info.device)
    if c.numel() == 0 or float(c.abs().max().item()) == 0.0:
        raise ValueError("no directed path from source to target")
    Q, inv_tau2 = torch.outer(c.to(_D), c.to(_D)), 1.0 / (float(tau) ** 2)
    return lambda n: (lambda v, b, _: (-v, b))(*_eval_effect(n, [info], [Q], inv_tau2))
