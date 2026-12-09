"""Monotone multiplicative optimizer for Kiefer Phi_q (q < 0) designs (§188, §191)."""
import torch

from ..criteria.kiefer import kiefer_certificate
from ..operators.information import weighted_information


def _finite(x: float) -> bool:
    return x == x and abs(x) != float("inf")


def kiefer_design(F: torch.Tensor, q: float, *, rho: float | None = None, tol: float = 1e-6,
                  max_iter: int = 100_000, initial_weights: torch.Tensor | None = None) -> dict[str, torch.Tensor | float | int | str]:
    """Monotone multiplicative Kiefer Phi_q optimizer for every q < 0 (§188, §191).

    Uses default exponent rho = 1 / (r + 1) (r = -q) and returns the §184 certificate
    efficiency_bound = S / max_i d_i <= eff(w); no iteration-rate claim is made.
    """
    if (not isinstance(F, torch.Tensor) or F.dtype != torch.float64 or F.ndim != 2
            or min(F.shape) < 1 or not bool(torch.isfinite(F).all())):
        raise ValueError("F must be a finite float64 (N, p) tensor")
    if isinstance(q, bool) or not isinstance(q, (int, float)) or not _finite(float(q)) or q >= 0.0:
        raise ValueError("kiefer_design requires finite q < 0 (for q = 0 use approximate_design)")
    r = -float(q)
    exp_rho = 1.0 / (r + 1.0) if rho is None else float(rho)
    if (isinstance(rho, bool) or (rho is not None and not isinstance(rho, (int, float)))
            or not _finite(exp_rho) or not (0.0 < exp_rho <= min(1.0, 1.0 / r))
            or (r == 1.0 and exp_rho == 1.0)):
        raise ValueError("rho must satisfy 0 < rho <= min(1, 1/r) and not (r == 1 and rho == 1)")
    if (isinstance(tol, bool) or not isinstance(tol, (int, float)) or not _finite(float(tol)) or tol < 0.0
            or type(max_iter) is not int or max_iter < 0):
        raise ValueError("require finite tol >= 0 and int max_iter >= 0")
    N = F.shape[0]
    nonzero = F.abs().sum(dim=1) > 0
    if initial_weights is None:
        w = F.new_full((N,), 1.0 / N)
    else:
        if (not isinstance(initial_weights, torch.Tensor) or initial_weights.shape != (N,)
                or initial_weights.dtype != torch.float64 or initial_weights.device != F.device
                or not bool(torch.isfinite(initial_weights).all()) or bool((initial_weights < 0).any())
                or bool((initial_weights[nonzero] <= 0).any()) or abs(float(initial_weights.sum()) - 1.0) > 1e-12):
            raise ValueError("initial_weights must be a float64 probability vector strictly positive on nonzero rows")
        w = initial_weights.clone()
    iterations, reason = 0, "max_iter"
    for it in range(max_iter):
        lam, U = torch.linalg.eigh(weighted_information(F, w))
        d = ((F @ U).square() * lam.pow(q - 1.0)).sum(dim=-1)
        S = float(lam.pow(q).sum())
        if S / float(d.max()) >= 1.0 - tol:
            iterations, reason = it, "certified"
            break
        w = w * d.pow(exp_rho)
        w = w / w.sum()
        iterations = it + 1
    cert = kiefer_certificate(F, w, q)
    if reason != "certified" and float(cert["efficiency_bound"]) >= 1.0 - tol:
        reason = "certified"
    return {"weights": w, "value": cert["value"], "efficiency_bound": cert["efficiency_bound"],
            "iterations": iterations, "reason": reason}
