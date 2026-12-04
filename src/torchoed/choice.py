"""MNL discrete choice information and D/DB/A-error (docs/P4_GATE.md §167)."""

import torch


def _validate(X: torch.Tensor, beta: torch.Tensor) -> None:
    if X.dtype != torch.float64 or beta.dtype != torch.float64:
        raise ValueError("X and beta must be float64 tensors")
    if X.device != beta.device:
        raise ValueError("X and beta must be on the same device")
    if X.ndim != 3 or X.shape[0] < 1 or X.shape[1] < 2 or X.shape[2] < 1:
        raise ValueError("X must have shape (S, J, p) with S >= 1, J >= 2, p >= 1")
    if beta.ndim not in (1, 2) or beta.shape[-1] != X.shape[2] or (beta.ndim == 2 and beta.shape[0] < 1):
        raise ValueError("beta must have shape (p,) or (R, p) with R >= 1")
    if not (torch.isfinite(X).all() and torch.isfinite(beta).all()):
        raise ValueError("X and beta must be finite")


def mnl_information(X: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """Return the MNL Fisher information matrix M(X, beta) per P4_GATE §167.

    Accepts X of shape (S, J, p) with J >= 2 and beta of shape (p,) or (R, p),
    returning (p, p) or (R, p, p) while preserving autograd.
    """
    _validate(X, beta)
    b = beta.unsqueeze(0) if beta.ndim == 1 else beta
    P = torch.softmax(torch.einsum("sjp,rp->rsj", X, b), dim=-1)
    mu = torch.einsum("rsj,sjp->rsp", P, X)
    Z = X.unsqueeze(0) - mu.unsqueeze(2)
    M = torch.einsum("rsj,rsjp,rsjq->rpq", P, Z, Z)
    return M[0] if beta.ndim == 1 else M


def choice_error(X: torch.Tensor, beta: torch.Tensor, criterion: str = "D") -> float:
    """Return local or Bayesian (DB/AB) D- or A-error per P4_GATE §167.

    Returns math.inf if any draw's information matrix is not positive definite.
    idefix conventions (A-error scaling, non-finite draws, no-choice reporting)
    are not yet verified (P4_GATE §167).
    """
    if criterion not in ("D", "A"):
        raise ValueError(f"criterion must be 'D' or 'A', got {criterion!r}")
    M = mnl_information(X, beta)
    if M.ndim == 2:
        M = M.unsqueeze(0)
    L, info = torch.linalg.cholesky_ex(M)
    if (info != 0).any():
        return float("inf")
    if criterion == "D":
        logdet = 2.0 * torch.diagonal(L, dim1=-2, dim2=-1).log().sum(dim=-1)
        return float(torch.exp(-logdet / X.shape[2]).mean().item())
    inv = torch.cholesky_inverse(L)
    return float(torch.diagonal(inv, dim1=-2, dim2=-1).sum(dim=-1).mean().item())
