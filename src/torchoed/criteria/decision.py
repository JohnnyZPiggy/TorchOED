"""Decision-focused expected value of sample information (P13 gate §254)."""

from itertools import combinations_with_replacement

import torch


def _check_simplex(t: torch.Tensor, name: str, dim: int, device: torch.device) -> None:
    if (not isinstance(t, torch.Tensor) or t.dtype != torch.float64 or t.device != device
            or not bool(torch.isfinite(t).all()) or bool((t < 0).any())
            or bool(((t.sum(dim=dim) - 1.0).abs() > 1e-12).any())):
        raise ValueError(f"{name} must be finite nonnegative float64 on {device} summing to 1")


def _repeat_likelihood(P: torch.Tensor, repeats: int) -> torch.Tensor:
    Y = P.shape[1]
    if repeats > 10 or Y > 30:
        raise ValueError(f"exact count-pattern EVSI requires repeats <= 10 and Y <= 30 (got repeats={repeats}, Y={Y})")
    rows = []
    for comb in combinations_with_replacement(range(Y), repeats):
        c = [0] * Y
        for y in comb:
            c[y] += 1
        rows.append(c)
    counts = P.new_tensor(rows)
    log_mult = torch.lgamma(P.new_tensor(float(repeats + 1))) - torch.lgamma(counts + 1.0).sum(dim=-1)
    pos = P > 0
    safe_log_P = torch.where(pos, P.clamp_min(1e-300).log(), torch.zeros_like(P))
    zero_hit = ((~pos).to(P.dtype) @ (counts > 0).to(P.dtype).T) > 0
    log_prob = log_mult[None, :] + safe_log_P @ counts.T
    return torch.where(zero_hit, torch.zeros_like(log_prob), log_prob.exp())


def evsi(prior: torch.Tensor, likelihood: torch.Tensor | list[torch.Tensor], utility: torch.Tensor, *,
         cost: torch.Tensor | float = 0.0, repeats: int = 1) -> dict[str, torch.Tensor]:
    """Exact finite-state/action EVSI, EVPI and Bayes expected regret (P13 gate §254).

    Differentiable in ``likelihood``, ``prior`` and ``utility`` by plain autograd
    through ``amax`` (subgradient at ties).
    """
    if not isinstance(prior, torch.Tensor) or prior.ndim != 1 or prior.shape[0] < 1:
        raise ValueError("prior must be a non-empty 1D float64 tensor")
    device, K = prior.device, prior.shape[0]
    _check_simplex(prior, "prior", 0, device)
    if (not isinstance(utility, torch.Tensor) or utility.ndim != 2 or utility.dtype != torch.float64
            or utility.device != device or utility.shape[0] < 1 or utility.shape[1] != K
            or not bool(torch.isfinite(utility).all())):
        raise ValueError("utility must be a finite float64 tensor of shape (J, K) matching prior")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be an integer >= 1")

    liks = [likelihood] if isinstance(likelihood, torch.Tensor) else list(likelihood) if isinstance(likelihood, list) else None
    if not liks:
        raise ValueError("likelihood must be a (K, Y) tensor or non-empty list of (K, Y_d) tensors")
    for idx, P in enumerate(liks):
        if not isinstance(P, torch.Tensor) or P.ndim != 2 or P.shape[0] != K or P.shape[1] < 1:
            raise ValueError(f"likelihood[{idx}] must have shape ({K}, Y_d) with Y_d >= 1")
        _check_simplex(P, f"likelihood[{idx}]", 1, device)

    D = len(liks)
    if isinstance(cost, (int, float)) and not isinstance(cost, bool):
        cost_t = prior.new_full((D,), float(cost))
    elif isinstance(cost, torch.Tensor) and cost.dtype == torch.float64 and cost.device == device and cost.ndim in (0, 1):
        cost_t = cost.expand(D) if cost.ndim == 0 else cost
    else:
        raise ValueError(f"cost must be a float or float64 tensor of shape () or ({D},)")
    if cost_t.shape != (D,) or not bool(torch.isfinite(cost_t).all()):
        raise ValueError(f"cost must be finite with shape () or ({D},)")

    baseline = (utility @ prior).max()
    evpi = (prior * utility.amax(dim=0)).sum() - baseline
    value = torch.stack([(utility @ (prior[:, None] * (P if repeats == 1 else _repeat_likelihood(P, repeats)))).amax(dim=0).sum() for P in liks])
    gross = value - baseline
    net = gross - cost_t
    return {"gross": gross, "net": net, "evpi": evpi, "regret": evpi - gross, "value": value, "baseline": baseline, "best": torch.argmax(net)}
