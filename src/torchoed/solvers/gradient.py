"""Gradient-based continuous experimental design solvers."""
from collections.abc import Callable
import torch


def gradient_design(
    objective: Callable[[torch.Tensor], torch.Tensor], X0: torch.Tensor, *,
    lower: float = -1.0, upper: float = 1.0, steps: int = 500, lr: float = 0.05
) -> dict[str, torch.Tensor | float]:
    """Maximize a differentiable scalar objective over a box by projected Adam ascent.

    This is a local method, so use several starts for nonconcave objectives; with fixed
    Monte Carlo samples and a reparameterized `y` it maximizes `nmc_eig`/`pce_eig`/bound
    estimates by autograd.
    """
    if (not isinstance(X0, torch.Tensor) or not X0.is_floating_point()
            or not lower < upper or type(steps) is not int or steps < 1 or not lr > 0):
        raise ValueError("require floating X0, lower < upper, positive int steps, and lr > 0")
    X = X0.detach().clone().clamp(lower, upper).requires_grad_(True)
    opt = torch.optim.Adam([X], lr=lr)
    history = torch.empty(steps + 1, dtype=X0.dtype, device=X0.device)
    with torch.no_grad():
        val = objective(X)
        history[0] = val
        best_val = float(val)
        best_x = X.detach().clone()
    for step in range(1, steps + 1):
        opt.zero_grad()
        (-objective(X)).backward()
        opt.step()
        with torch.no_grad():
            X.clamp_(lower, upper)
            val = objective(X)
            history[step] = val
            fv = float(val)
            if fv > best_val:
                best_val = fv
                best_x = X.detach().clone()
    return {"design": best_x, "value": best_val, "history": history}
