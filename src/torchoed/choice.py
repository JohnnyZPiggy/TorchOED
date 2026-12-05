"""MNL and MaxDiff discrete choice information and D/DB/A-error (docs/P4_GATE.md §167, §171)."""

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


def maxdiff_information(X: torch.Tensor, beta: torch.Tensor, model: str = "sequential") -> torch.Tensor:
    """Return the MaxDiff Fisher information matrix per docs/P4_GATE.md §171.

    Accepts X of shape (S, J, p) with J >= 3 and beta of shape (p,) or (R, p),
    returning (p, p) or (R, p, p) while preserving autograd.
    """
    _validate(X, beta)
    J = X.shape[1]
    if J < 3:
        raise ValueError("X must have J >= 3 alternatives for MaxDiff")
    if model not in ("sequential", "paired"):
        raise ValueError(f"model must be 'sequential' or 'paired', got {model!r}")
    mask = ~torch.eye(J, dtype=torch.bool, device=X.device)
    if model == "paired":
        Y = (X.unsqueeze(2) - X.unsqueeze(1))[:, mask]
        return mnl_information(Y, beta)
    b = beta.unsqueeze(0) if beta.ndim == 1 else beta
    u = torch.einsum("sjp,rp->rsj", X, b)
    P = torch.softmax(u, dim=-1)
    idx = torch.arange(J, device=X.device).expand(J, J)[mask].reshape(J, J - 1)
    X_nb = X[:, idx]
    Q = torch.softmax(-u[:, :, idx], dim=-1)
    mu_b = torch.einsum("rsbk,sbkp->rsbp", Q, X_nb)
    Z_b = X_nb.unsqueeze(0) - mu_b.unsqueeze(3)
    M_cond = torch.einsum("rsbk,rsbkp,rsbkq->rpq", P.unsqueeze(-1) * Q, Z_b, Z_b)
    return mnl_information(X, beta) + (M_cond[0] if beta.ndim == 1 else M_cond)


def choice_error(X: torch.Tensor, beta: torch.Tensor, criterion: str = "D", *, model: str = "mnl") -> float:
    """Return local or Bayesian (DB/AB) D- or A-error per docs/P4_GATE.md §167, §171.

    Returns math.inf if any draw's information matrix is not positive definite.
    idefix conventions (A-error scaling, non-finite draws, no-choice reporting)
    are not yet verified (P4_GATE §167).
    """
    if criterion not in ("D", "A"):
        raise ValueError(f"criterion must be 'D' or 'A', got {criterion!r}")
    if model == "mnl":
        M = mnl_information(X, beta)
    elif model in ("sequential", "paired"):
        M = maxdiff_information(X, beta, model)
    else:
        raise ValueError(f"model must be 'mnl', 'sequential', or 'paired', got {model!r}")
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


def choice_design(candidates: torch.Tensor, n_sets: int, n_alts: int, beta: torch.Tensor, criterion: str = "D", *,
                  restarts: int = 5, max_iter: int = 50, generator: torch.Generator | None = None,
                  model: str = "mnl") -> dict[str, object]:
    """Find a discrete choice design by multi-start single-row exchange.

    Minimizes local or Bayesian D-/A-error (docs/P4_GATE.md §167, §171) over distinct
    alternatives per choice set; results are locally optimal for single-row exchanges only.
    """
    if model not in ("mnl", "sequential", "paired"):
        raise ValueError(f"model must be 'mnl', 'sequential', or 'paired', got {model!r}")
    min_alts = 2 if model == "mnl" else 3
    for name, val, lo in (("n_sets", n_sets, 1), ("n_alts", n_alts, min_alts), ("restarts", restarts, 1), ("max_iter", max_iter, 1)):
        if isinstance(val, bool) or not isinstance(val, int) or val < lo:
            raise ValueError(f"{name} must be an int >= {lo}, got {val!r}")
    if criterion not in ("D", "A"):
        raise ValueError(f"criterion must be 'D' or 'A', got {criterion!r}")
    if candidates.ndim != 2 or candidates.shape[0] < n_alts or candidates.shape[1] < 1:
        raise ValueError("candidates must have shape (m, p) with m >= n_alts and p >= 1")
    _validate(candidates.unsqueeze(0), beta)

    m = candidates.shape[0]
    best: dict[str, object] | None = None
    best_overall = float("inf")

    for _ in range(restarts):
        ids = torch.stack([torch.randperm(m, generator=generator)[:n_alts] for _ in range(n_sets)])
        err = choice_error(candidates[ids], beta, criterion, model=model)
        converged = False
        iters = 0
        for iters in range(1, max_iter + 1):
            improved = False
            for s in range(n_sets):
                for j in range(n_alts):
                    in_set = set(ids[s].tolist())
                    old_c = int(ids[s, j].item())
                    best_c = -1
                    best_err = float("inf")
                    for c in range(m):
                        if c in in_set:
                            continue
                        ids[s, j] = c
                        e = choice_error(candidates[ids], beta, criterion, model=model)
                        if e < best_err:
                            best_err = e
                            best_c = c
                    if best_c >= 0 and best_err < float("inf") and (err == float("inf") or best_err < err * (1.0 - 1e-12)):
                        ids[s, j] = best_c
                        err = best_err
                        improved = True
                    else:
                        ids[s, j] = old_c
            if not improved:
                converged = True
                break
        if best is None or err < best_overall:
            best_overall = err
            best = {"ids": ids, "X": candidates[ids], "error": float(err), "iterations": iters, "converged": converged}

    assert best is not None
    return best
