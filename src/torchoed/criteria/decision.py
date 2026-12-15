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


def worst_case_risk(risk: torch.Tensor, prior: torch.Tensor, *, ambiguity: str, radius: float) -> dict[str, torch.Tensor]:
    """Compute the §261 (a) worst-case expected risk over a TV or KL ball; float64, not outward-rounded."""
    if not isinstance(prior, torch.Tensor) or prior.ndim != 1 or prior.shape[0] < 1:
        raise ValueError("prior must be a non-empty 1D float64 tensor")
    dev, K = prior.device, prior.shape[0]
    _check_simplex(prior, "prior", 0, dev)
    if (not isinstance(risk, torch.Tensor) or risk.shape != (K,) or risk.dtype != torch.float64
            or risk.device != dev or not bool(torch.isfinite(risk).all())
            or ambiguity not in ("tv", "kl") or isinstance(radius, bool)
            or not isinstance(radius, (int, float)) or radius < 0.0 or radius != radius or radius == float("inf")):
        raise ValueError("invalid risk, ambiguity, or radius")
    rad = float(radius)
    if ambiguity == "tv":
        _, idx = torch.sort(risk)
        p_s = prior[idx]
        move = torch.minimum((rad - (torch.cumsum(p_s, dim=0) - p_s)).clamp_min(0.0), p_s)
        move[-1] = 0.0
        pi_s = p_s - move
        pi_s[-1] = pi_s[-1] + move.sum()
        pi = torch.empty_like(prior)
        pi[idx] = pi_s
        return {"value": (pi * risk).sum(), "prior": pi}

    m_val = risk.max()
    if rad == 0.0 or float((m_val - risk.min()).item()) == 0.0:
        return {"value": (prior * risk).sum(), "prior": prior.clone()}
    top = risk >= m_val - 1e-15
    p_top = prior[top].sum()
    if float(p_top.item()) > 0.0 and rad >= float(-p_top.log().item()):
        return {"value": m_val, "prior": torch.where(top, prior / p_top, torch.zeros_like(prior))}
    pos = prior > 0.0
    r_pos = risk[pos] - m_val
    lp_pos = prior[pos].log()
    lo, hi, u = -60.0, 60.0, 0.0
    for _ in range(200):
        inv_lam = torch.exp(prior.new_tensor(-u))
        log_q = torch.log_softmax(lp_pos + r_pos * inv_lam, dim=0)
        q = log_q.exp()
        kl = float(torch.where(q > 0.0, q * (log_q - lp_pos), torch.zeros_like(q)).sum().item())
        lo, hi = (u, hi) if kl > rad else (lo, u)
        if hi - lo <= 1e-14 or abs(kl - rad) <= 1e-15:
            break
        mu = (q * r_pos).sum()
        dkl = -float(((q * (r_pos - mu).square()).sum() * inv_lam * inv_lam).item())
        cand = u - (kl - rad) / dkl if dkl < -1e-30 else 0.5 * (lo + hi)
        u = cand if lo < cand < hi else 0.5 * (lo + hi)
    log_p = torch.where(pos, prior.clamp_min(1e-300).log(), prior.new_tensor(float("-inf")))
    pi = torch.softmax(log_p + (risk - m_val) * torch.exp(prior.new_tensor(-u)), dim=0)
    return {"value": (pi * risk).sum(), "prior": pi}


def robust_evsi(
    prior: torch.Tensor, likelihood: torch.Tensor | list[torch.Tensor], utility: torch.Tensor, *,
    ambiguity: str, radius: float, tol: float = 1e-8, max_iter: int = 20_000,
) -> dict[str, torch.Tensor]:
    """Compute certified §261 (b)-(c) TV/KL robust Bayes risk and robust gross EVSI brackets via entropic mirror descent; float64, not outward-rounded."""
    if not isinstance(prior, torch.Tensor) or prior.ndim != 1 or prior.shape[0] < 1:
        raise ValueError("prior must be a non-empty 1D float64 tensor")
    dev, K = prior.device, prior.shape[0]
    _check_simplex(prior, "prior", 0, dev)
    if (not isinstance(utility, torch.Tensor) or utility.ndim != 2 or utility.dtype != torch.float64
            or utility.device != dev or utility.shape[0] < 1 or utility.shape[1] != K or not bool(torch.isfinite(utility).all())
            or ambiguity not in ("tv", "kl") or isinstance(radius, bool) or not isinstance(radius, (int, float))
            or radius < 0.0 or radius != radius or radius == float("inf") or tol < 0.0 or type(max_iter) is not int or max_iter < 1):
        raise ValueError("invalid utility, ambiguity, radius, tol, or max_iter")
    liks = [likelihood] if isinstance(likelihood, torch.Tensor) else list(likelihood) if isinstance(likelihood, list) else None
    if not liks:
        raise ValueError("likelihood must be a (K, Y) tensor or non-empty list of (K, Y_d) tensors")
    for idx, P in enumerate(liks):
        if not isinstance(P, torch.Tensor) or P.ndim != 2 or P.shape[0] != K or P.shape[1] < 1:
            raise ValueError(f"likelihood[{idx}] must have shape ({K}, Y_d) with Y_d >= 1")
        _check_simplex(P, f"likelihood[{idx}]", 1, dev)

    loss = utility.amax(dim=0, keepdim=True) - utility
    J, l_max = utility.shape[0], max(float(loss.max().item()), 1e-12)

    def _solve(P: torch.Tensor) -> tuple[float, float, int]:
        z = prior.new_full((P.shape[1], J), 1.0 / J)
        z_bar, pi_bar = z.clone(), torch.zeros_like(prior)
        lo_v, hi_v = -float("inf"), float("inf")
        for t in range(1, max_iter + 1):
            wc = worst_case_risk(((z @ loss) * P.T).sum(dim=0), prior, ambiguity=ambiguity, radius=radius)
            pi_t = wc["prior"]
            z_bar = z_bar + (z - z_bar) / t
            pi_bar = pi_bar + (pi_t - pi_bar) / t
            hi_v = min(hi_v, float(wc["value"].item()))
            lo_v = max(lo_v, float((loss @ (pi_t[:, None] * P)).amin(dim=0).sum().item()))
            if t == 1 or t % 20 == 0 or t == max_iter:
                hi_v = min(hi_v, float(worst_case_risk(((z_bar @ loss) * P.T).sum(dim=0), prior, ambiguity=ambiguity, radius=radius)["value"].item()))
                lo_v = max(lo_v, float((loss @ (pi_bar[:, None] * P)).amin(dim=0).sum().item()))
            if hi_v - lo_v <= tol:
                return lo_v, hi_v, t
            z = torch.softmax(z.clamp_min(1e-300).log() - (1.0 / (l_max * (t ** 0.5))) * ((P.T * pi_t[None, :]) @ loss.T), dim=1)
        return lo_v, hi_v, max_iter

    l_no, u_no, it_no = _solve(prior.new_ones((K, 1)))
    sols = [_solve(P) for P in liks]
    lower, upper = prior.new_tensor([s[0] for s in sols]), prior.new_tensor([s[1] for s in sols])
    lower_no, upper_no = prior.new_tensor(l_no), prior.new_tensor(u_no)
    return {"lower": lower, "upper": upper, "lower_no": lower_no, "upper_no": upper_no,
            "gross_lower": lower_no - upper, "gross_upper": upper_no - lower,
            "iterations": torch.tensor([s[2] for s in sols] + [it_no], dtype=torch.int64, device=dev)}
