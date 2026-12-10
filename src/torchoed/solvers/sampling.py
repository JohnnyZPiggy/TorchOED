"""D-optimal ODE sampling-time design with continuous-time certificate (P8 gate §203)."""

from collections.abc import Callable
import torch

from .approximate import approximate_design


def _fin(x: float) -> bool:
    return x == x and abs(x) != float("inf")


def sampling_time_design(
    sensitivity: Callable[[torch.Tensor], torch.Tensor],
    t_max: float,
    *,
    n_grid: int = 1001,
    derivative_bounds: tuple[float, float, float],
    delta: float = 0.0,
    tol: float = 1e-10,
) -> dict[str, torch.Tensor | float | int]:
    """D-optimal sampling times on [0, t_max] with continuous-time efficiency bound (P8 gate §203 (a)-(b)).

    ``derivative_bounds`` (S0, S1, S2) and ``delta`` are caller-certified bounds on the true sensitivity;
    float64 bounds, not interval certificates.
    """
    if (isinstance(t_max, bool) or not _fin(float(t_max)) or float(t_max) <= 0.0
            or type(n_grid) is not int or n_grid < 2
            or len(derivative_bounds) != 3 or any(isinstance(v, bool) or not _fin(float(v)) or float(v) < 0.0 for v in derivative_bounds)
            or isinstance(delta, bool) or not _fin(float(delta)) or float(delta) < 0.0):
        raise ValueError("invalid sampling_time_design inputs")
    times = torch.linspace(0.0, float(t_max), n_grid, dtype=torch.float64)
    S_grid = sensitivity(times)
    if (not isinstance(S_grid, torch.Tensor) or S_grid.ndim != 2 or S_grid.shape[0] != n_grid
            or S_grid.shape[1] < 1 or S_grid.shape[1] > n_grid
            or S_grid.dtype != torch.float64 or not bool(torch.isfinite(S_grid).all())):
        raise ValueError("sensitivity(t) must return finite float64 (n_grid, p) with 1 <= p <= n_grid")
    p = int(S_grid.shape[1])
    res = approximate_design(S_grid, "D", tol=tol)
    w = res["weights"]
    assert isinstance(w, torch.Tensor)
    M = S_grid.T @ (w[:, None] * S_grid)
    evals, evecs = torch.linalg.eigh(0.5 * (M + M.T))
    lam = float(evals[0])
    dt = float(t_max) / (n_grid - 1)
    S0, S1, S2 = (float(v) for v in derivative_bounds)
    d_max = float((((S_grid @ ((evecs / evals) @ evecs.T)) * S_grid).sum(dim=-1)).max()) if lam > 0.0 else float("inf")
    if delta == 0.0:
        cont_eff = p / (d_max + 2.0 * (S1 * S1 + S0 * S2) * (dt * dt) / (8.0 * lam)) if lam > 0.0 else 0.0
    else:
        e = 2.0 * S0 * float(delta) + float(delta) ** 2
        if e >= lam:
            cont_eff = 0.0
        else:
            U = ((max(d_max, 0.0) ** 0.5 + float(delta) / (lam ** 0.5)) ** 2) / (1.0 - e / lam)
            U += (S1 * S1 + S0 * S2) * (dt * dt) / (4.0 * (lam - e))
            cont_eff = p / U
    return {
        "weights": w, "times": times, "value": float(res["value"]),
        "grid_efficiency_bound": float(res["efficiency_bound"]),
        "continuum_efficiency_bound": float(cont_eff), "iterations": int(res["iterations"]),
    }
