"""Decision-focused expected value of sample information (P13 gate §254, §256, §261)."""

from itertools import combinations_with_replacement, product

import torch

from ..solvers.kl_risk import _kl_rule
from ..solvers.linear_program import _solve_lp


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


def _robust_value(
    prior: torch.Tensor, P: torch.Tensor, loss: torch.Tensor,
    ambiguity: str, radius: float, tol: float, max_iter: int,
) -> tuple[float, float, int]:
    dev, K = prior.device, prior.shape[0]
    J, l_max = loss.shape[0], max(float(loss.max().item()), 1e-12)
    Y = P.shape[1]
    lo_v, hi_v, lp_it = -float("inf"), float("inf"), 0
    if ambiguity == "tv":
        nz, nv = Y * J, Y * J + 2 + 3 * K
        R = (P[:, :, None] * loss.T[:, None, :]).reshape(K, nz)
        c = prior.new_zeros(nv)
        c[:nz], c[nz + 1], c[nz + 2:nz + 2 + K] = prior @ R, float(radius), prior
        G, b = prior.new_zeros((2 * K, nv)), prior.new_zeros(Y + 2 * K)
        b[:Y] = 1.0
        eye_k = torch.eye(K, dtype=prior.dtype, device=dev)
        G[:K, :nz], G[:K, nz:nz + 2], G[:K, nz + 2 + K:nz + 2 + 2 * K] = -R, 1.0, -eye_k
        G[K:, :nz], G[K:, nz], G[K:, nz + 2:nz + 2 + K], G[K:, nz + 2 + 2 * K:] = R, -1.0, eye_k, -eye_k
        def check(x_lp: torch.Tensor, y_lp: torch.Tensor) -> bool:
            nonlocal lo_v, hi_v
            z0 = x_lp[:nz].reshape(Y, J).clamp_min(0.0)
            rs = z0.sum(dim=1, keepdim=True)
            z0 = torch.where(rs > 0.0, z0 / rs.clamp_min(1e-300), prior.new_full((Y, J), 1.0 / J))
            # Mass moved away must equal mass added (<= radius); shrinking the removal only raises the bound.
            y1, y2 = y_lp[Y:Y + K].clamp_min(0.0), torch.minimum(y_lp[Y + K:].clamp_min(0.0), prior)
            pi0 = prior + y1 - y2 * (y1.sum() / y2.sum().clamp_min(1e-300)).clamp_max(1.0)
            pi0 = pi0 / pi0.sum()
            tv = 0.5 * float((pi0 - prior).abs().sum().item())
            if tv > float(radius):
                pi0 = prior + (float(radius) / tv) * (pi0 - prior)
            hi_v = min(hi_v, float(worst_case_risk(((z0 @ loss) * P.T).sum(dim=0), prior, ambiguity="tv", radius=radius)["value"].item()))
            lo_v = max(lo_v, float((loss @ (pi0[:, None] * P)).amin(dim=0).sum().item()))
            return hi_v - lo_v <= tol

        x_lp, y_lp, lp_it = _solve_lp(c, G, b, Y, J, check=check)
        if check(x_lp, y_lp):
            return lo_v, hi_v, lp_it
    else:
        def evaluate(z: torch.Tensor, pi: torch.Tensor) -> bool:
            nonlocal lo_v, hi_v
            wc = worst_case_risk(((z @ loss) * Q.T).sum(dim=0), prior, ambiguity="kl", radius=radius)
            hi_v = min(hi_v, float(wc["value"].item()))
            lo_v = max(lo_v, *(float((loss @ (q[:, None] * P)).amin(dim=0).sum().item()) for q in (wc["prior"], pi)))
            return hi_v - lo_v <= tol

        Q = P[:, P.amax(dim=0) > 0.0]
        nominal = torch.nn.functional.one_hot((loss @ (prior[:, None] * Q)).argmin(dim=0), J).to(prior)
        if evaluate(nominal, prior):
            return lo_v, hi_v, 0
        lp_it = _kl_rule(prior, Q, loss, float(radius), evaluate)
        if hi_v - lo_v <= tol:
            return lo_v, hi_v, lp_it
    z = prior.new_full((Y, J), 1.0 / J)
    z_bar, pi_bar = z.clone(), torch.zeros_like(prior)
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
            return lo_v, hi_v, lp_it + t
        z = torch.softmax(z.clamp_min(1e-300).log() - (1.0 / (l_max * (t ** 0.5))) * ((P.T * pi_t[None, :]) @ loss.T), dim=1)
    return lo_v, hi_v, lp_it + max_iter


def robust_evsi(
    prior: torch.Tensor, likelihood: torch.Tensor | list[torch.Tensor], utility: torch.Tensor, *,
    ambiguity: str, radius: float, tol: float = 1e-8, max_iter: int = 20_000,
) -> dict[str, torch.Tensor]:
    """Compute certified §261 (b)-(c) TV/KL robust Bayes risk and robust gross EVSI brackets (LP for TV, interior-point search for KL, entropic mirror descent fallback); float64, not outward-rounded."""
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
    l_no, u_no, it_no = _robust_value(prior, prior.new_ones((K, 1)), loss, ambiguity, radius, tol, max_iter)
    sols = [_robust_value(prior, P, loss, ambiguity, radius, tol, max_iter) for P in liks]
    lower, upper = prior.new_tensor([s[0] for s in sols]), prior.new_tensor([s[1] for s in sols])
    lower_no, upper_no = prior.new_tensor(l_no), prior.new_tensor(u_no)
    return {"lower": lower, "upper": upper, "lower_no": lower_no, "upper_no": upper_no,
            "gross_lower": lower_no - upper, "gross_upper": upper_no - lower,
            "iterations": torch.tensor([s[2] for s in sols] + [it_no], dtype=torch.int64, device=dev)}


def robust_risk_difference(
    prior: torch.Tensor, likelihood_d: torch.Tensor, likelihood_e: torch.Tensor, utility: torch.Tensor, *,
    ambiguity: str, radius: float, cost_d: float = 0.0, cost_e: float = 0.0, tol: float = 1e-8, max_iter: int = 20_000,
) -> dict[str, torch.Tensor]:
    """certified §334 (j) worst-case-difference bracket (rule enumeration, J^Y_e robust solves) and the M bracket; float64, not outward-rounded."""
    for c in (cost_d, cost_e):
        if isinstance(c, bool) or not isinstance(c, (int, float)) or c != c or abs(float(c)) == float("inf"):
            raise ValueError("cost_d and cost_e must be finite floats")
    ev = robust_evsi(prior, [likelihood_d, likelihood_e], utility, ambiguity=ambiguity, radius=radius, tol=tol, max_iter=max_iter)
    loss = utility.amax(dim=0, keepdim=True) - utility
    J, Y_e = utility.shape[0], likelihood_e.shape[1]
    best_lo, best_hi = -float("inf"), -float("inf")
    for rho in product(range(J), repeat=Y_e):
        r = (loss[list(rho), :] * likelihood_e.T).sum(dim=0)
        kappa = max(float(r.max().item()), 0.0)
        lo, hi, _ = _robust_value(prior, likelihood_d, loss + (kappa - r)[None, :], ambiguity, radius, tol, max_iter)
        best_lo, best_hi = max(best_lo, lo - kappa), max(best_hi, hi - kappa)
    dc = float(cost_d) - float(cost_e)
    return {
        "lower": prior.new_tensor(best_lo + dc), "upper": prior.new_tensor(best_hi + dc),
        "value_lower": ev["lower"][0] - ev["upper"][1] + dc, "value_upper": ev["upper"][0] - ev["lower"][1] + dc,
        "rules": torch.tensor(J ** Y_e, dtype=torch.int64, device=prior.device),
    }


def _ndtr_diff(lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    inv_s2 = 0.5 ** 0.5
    return torch.where(
        lo >= 0.0,
        0.5 * (torch.special.erfc(lo * inv_s2) - torch.special.erfc(hi * inv_s2)),
        torch.where(hi <= 0.0, 0.5 * (torch.special.erfc(-hi * inv_s2) - torch.special.erfc(-lo * inv_s2)),
                    0.5 * (torch.special.erf(hi * inv_s2) - torch.special.erf(lo * inv_s2))),
    )


def _evsi_1d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact E[max_j (a_j + b_j Z)] for Z ~ N(0, 1), vectorised over leading dims (§283 (a))."""
    J = a.shape[-1]
    idx = torch.arange(J, device=a.device)
    db = b[..., :, None] - b[..., None, :]
    da = a[..., None, :] - a[..., :, None]
    pos, neg = db > 0.0, db < 0.0
    ratio = torch.where(pos | neg, da / torch.where(pos | neg, db, torch.ones_like(db)), torch.zeros_like(da))
    lo = torch.where(pos, ratio, torch.full_like(ratio, -float("inf"))).amax(dim=-1)
    hi = torch.where(neg, ratio, torch.full_like(ratio, float("inf"))).amin(dim=-1)
    tied_out = (db == 0.0) & ((da > 0.0) | ((da == 0.0) & (idx[None, :] < idx[:, None])))
    active = (lo < hi) & ~tied_out.any(dim=-1)
    lo_s, hi_s = torch.where(active, lo, torch.zeros_like(lo)), torch.where(active, hi, torch.zeros_like(hi))
    dphi_cdf = _ndtr_diff(lo_s, hi_s)
    inv_s2p = (2.0 * torch.pi) ** -0.5
    dphi_pdf = ((-0.5 * lo_s.square()).exp() - (-0.5 * hi_s.square()).exp()) * inv_s2p
    return torch.where(active, a * dphi_cdf + b * dphi_pdf, torch.zeros_like(a)).sum(dim=-1)


def _evsi_2d_bracket(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    """Certified float64 bracket [E_lo, E_hi] for E[max_j (a_j + b_j^T Z)], Z ~ N(0, I_2) (§283 (b))."""
    b1, b2, J, dev = b[:, 0], b[:, 1], a.shape[0], a.device
    M = float(b1.abs().max().item())
    if M == 0.0:
        v = float(_evsi_1d(a, b2).item())
        return v, v
    chunk = max(1, 10_000_000 // (J * J))

    def eval_g(xs: torch.Tensor) -> torch.Tensor:
        return torch.cat([_evsi_1d(a[None, :] + c[:, None] * b1[None, :], b2) for c in xs.split(chunk)])

    R, inv_s2p = 9.0, (2.0 * torch.pi) ** -0.5
    P_t = 0.5 * float(torch.special.erfc(a.new_tensor(R * (0.5 ** 0.5))).item())
    phi_R = float((-0.5 * a.new_tensor(R * R)).exp().item()) * inv_s2p
    c_t = phi_R / P_t
    V_t = max(0.0, R * phi_R + P_t - P_t * c_t * c_t)
    g_tail = eval_g(a.new_tensor([-c_t, c_t]))
    tail_lo = P_t * float((g_tail[0] + g_tail[1]).item())
    tail_hi = tail_lo + 2.0 * M * ((P_t * V_t) ** 0.5)
    k = 1024
    while True:
        h = 2.0 * R / k
        edges = torch.linspace(-R, R, k + 1, dtype=torch.float64, device=dev)
        lo, hi = edges[:-1], edges[1:]
        P = _ndtr_diff(lo, hi)
        c = ((-0.5 * lo.square()).exp() - (-0.5 * hi.square()).exp()) * inv_s2p / P
        g_e, g_c = eval_g(edges), eval_g(c)
        e_lo = float((P * g_c).sum().item()) + tail_lo
        e_hi = float((P * ((hi - c) * g_e[:-1] + (c - lo) * g_e[1:]) / h).sum().item()) + tail_hi
        if e_hi - e_lo <= 1e-10 * max(1.0, abs(e_lo)) or k >= 1 << 22:
            return e_lo, e_hi
        k *= 2


def gaussian_evsi(design: torch.Tensor, prior_mean: torch.Tensor, prior_cov: torch.Tensor, noise_std: float,
                  alpha: torch.Tensor, beta: torch.Tensor, *, cost: torch.Tensor | float = 0.0,
                  tau: float | None = None, samples: int = 0,
                  generator: torch.Generator | None = None) -> dict[str, torch.Tensor]:
    """Gaussian-linear EVSI: exact J=2 closed form, deterministic §283 path, smooth surrogate, and MC (P13 §256, §283).

    The exact J=2 path and smoothed path (``tau`` given) are differentiable in ``design`` by autograd.
    For ``J >= 3``, ``p <= 2``, ``tau is None``, ``samples == 0``, uses the deterministic §283 path (not differentiable at ties; float64 bracket, not outward-rounded).
    """
    if (not isinstance(design, torch.Tensor) or design.ndim not in (2, 3) or design.dtype != torch.float64
            or min(design.shape) < 1 or not bool(torch.isfinite(design).all())):
        raise ValueError("design must be a finite non-empty float64 tensor of shape (n, p) or (D, n, p)")
    X = design.unsqueeze(0) if design.ndim == 2 else design
    D, n, p = X.shape
    dev = X.device
    for name, t, shape in (("prior_mean", prior_mean, (p,)), ("prior_cov", prior_cov, (p, p))):
        if not isinstance(t, torch.Tensor) or t.shape != shape or t.dtype != torch.float64 or t.device != dev or not bool(torch.isfinite(t).all()):
            raise ValueError(f"{name} must be a finite float64 tensor of shape {shape} on {dev}")
    if float((prior_cov - prior_cov.T).abs().max().item()) > 1e-10 or float(torch.linalg.eigvalsh(0.5 * (prior_cov + prior_cov.T))[0].item()) < -1e-12:
        raise ValueError("prior_cov must be symmetric positive semidefinite")
    if (not isinstance(alpha, torch.Tensor) or alpha.ndim != 1 or alpha.shape[0] < 2 or alpha.dtype != torch.float64
            or alpha.device != dev or not bool(torch.isfinite(alpha).all())):
        raise ValueError("alpha must be a finite float64 tensor of shape (J,) with J >= 2")
    J = alpha.shape[0]
    if (not isinstance(beta, torch.Tensor) or beta.shape != (J, p) or beta.dtype != torch.float64
            or beta.device != dev or not bool(torch.isfinite(beta).all())):
        raise ValueError(f"beta must be a finite float64 tensor of shape ({J}, {p})")
    if isinstance(noise_std, bool) or not isinstance(noise_std, (int, float)) or noise_std != noise_std or noise_std == float("inf") or noise_std <= 0.0:
        raise ValueError("noise_std must be a finite positive float")
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 0:
        raise ValueError("samples must be a non-negative integer")
    if tau is not None and (isinstance(tau, bool) or not isinstance(tau, (int, float)) or tau != tau or tau == float("inf") or tau <= 0.0):
        raise ValueError("tau must be None or a finite positive float")
    if isinstance(cost, (int, float)) and not isinstance(cost, bool):
        cost_t = X.new_full((D,), float(cost))
    elif isinstance(cost, torch.Tensor) and cost.dtype == torch.float64 and cost.device == dev and cost.ndim in (0, 1):
        cost_t = cost.expand(D) if cost.ndim == 0 else cost
    else:
        raise ValueError(f"cost must be a float or float64 tensor of shape () or ({D},)")
    if cost_t.shape != (D,) or not bool(torch.isfinite(cost_t).all()):
        raise ValueError(f"cost must be finite with shape () or ({D},)")

    A = prior_cov @ X.transpose(-2, -1)
    K = X @ A + (float(noise_std) ** 2) * torch.eye(n, dtype=torch.float64, device=dev)
    C = torch.linalg.cholesky(K)
    L_t = torch.linalg.solve_triangular(C, A.transpose(-2, -1), upper=False)  # (D, n, p)

    if J == 2 and tau is None:
        b = beta[0] - beta[1]
        a = ((alpha[0] - alpha[1]) + (b * prior_mean).sum()).abs()
        v = (L_t @ b).square().sum(dim=-1)
        pos = v > 0.0
        s = torch.where(pos, torch.where(pos, v, torch.ones_like(v)).sqrt(), torch.zeros_like(v))
        if float(a.item()) == 0.0:
            gross = s / ((2.0 * torch.pi) ** 0.5)
        else:
            safe_s0 = torch.where(pos, s, torch.ones_like(v))
            active = pos & (a <= 37.0 * safe_s0)
            safe_s = torch.where(active, s, torch.ones_like(v))
            z = torch.where(active, a / safe_s, torch.ones_like(v))
            log_A = safe_s.log() - 0.5 * z.square() - 0.5 * X.new_tensor(2.0 * torch.pi).log()
            log_B = a.log() + torch.special.log_ndtr(-z)
            gross = torch.where(active, torch.exp(log_A) * (-torch.expm1((log_B - log_A).clamp_max(0.0))), torch.zeros_like(v))
        zeros = torch.zeros_like(gross)
        return {"gross": gross, "net": gross - cost_t, "stderr": zeros, "bias_bound": zeros.clone()}

    if samples <= 0:
        if tau is None and p <= 2:
            a = alpha + beta @ prior_mean
            max_a = float(a.amax().item())
            gross_vals, bound_vals = [], []
            for d_i in range(D):
                S = L_t[d_i].T @ L_t[d_i]
                ev, V = torch.linalg.eigh(0.5 * (S + S.T))
                b_mat = beta @ (V * ev.clamp_min(0.0).sqrt()[None, :])
                if p == 1:
                    e_lo = e_hi = float(_evsi_1d(a, b_mat[:, 0]).item())
                else:
                    e_lo, e_hi = _evsi_2d_bracket(a, b_mat)
                gross_vals.append(0.5 * (e_lo + e_hi) - max_a)
                bound_vals.append(0.5 * (e_hi - e_lo))
            gross = X.new_tensor(gross_vals)
            return {"gross": gross, "net": gross - cost_t, "stderr": X.new_zeros((D,)), "bias_bound": X.new_tensor(bound_vals)}
        raise ValueError("samples > 0 is required for smoothed or J > 2 with p > 2 Gaussian EVSI")
    xi = torch.randn((samples, n), generator=generator, device=dev, dtype=torch.float64)
    base = alpha + beta @ prior_mean
    scores = base[None, :, None] + (beta @ L_t.transpose(-2, -1)) @ xi.T
    if tau is not None:
        t_val = float(tau)
        per_draw = t_val * torch.logsumexp(scores / t_val, dim=1) - t_val * torch.logsumexp(base / t_val, dim=0)
        bias_bound = X.new_full((D,), t_val) * X.new_tensor(float(J)).log()
    else:
        per_draw = scores.amax(dim=1) - base.amax(dim=0)
        bias_bound = X.new_zeros((D,))
    gross = per_draw.mean(dim=-1)
    stderr = per_draw.std(dim=-1, unbiased=True) / (samples ** 0.5) if samples > 1 else X.new_zeros((D,))
    return {"gross": gross, "net": gross - cost_t, "stderr": stderr, "bias_bound": bias_bound}


def _design_risk(pi: torch.Tensor, P: torch.Tensor, loss: torch.Tensor, cost_d: float) -> float:
    return float((loss @ (pi[:, None] * P)).amin(dim=0).sum().item()) + cost_d


def _regret_oracle(
    prior: torch.Tensor, liks: list[torch.Tensor], loss: torch.Tensor, cost_t: torch.Tensor,
    xi: torch.Tensor, rad: float, comparators: list[int],
) -> tuple[float, float, torch.Tensor, int]:
    K, J = prior.shape[0], loss.shape[0]
    active = [d for d in range(len(liks)) if float(xi[d].item()) > 0.0]
    M = sum(liks[d].shape[1] for d in active)
    G = prior.new_zeros((K + 1 + M * J, 3 * K + 1 + M * (J + 1)))
    b, c = prior.new_zeros(2 + K + M * J), prior.new_zeros(3 * K + 1 + M * (J + 1))
    b[0], b[1:1 + K], b[1 + K] = 1.0, prior, 2.0 * rad
    eye_k = torch.eye(K, dtype=torch.float64, device=prior.device)
    G[:K, :K], G[:K, K + M:2 * K + M], G[:K, 2 * K + M:3 * K + M] = eye_k, -eye_k, eye_k
    G[K, K + M:3 * K + M + 1] = 1.0
    row, t_col, s_col = K + 1, K, 3 * K + 1 + M
    for d in active:
        P, wd = liks[d], float(xi[d].item())
        for y in range(P.shape[1]):
            c[t_col] = -wd
            for j in range(J):
                G[row, :K], G[row, t_col], G[row, s_col] = -(loss[j] * P[:, y]), 1.0, 1.0
                row += 1; s_col += 1
            t_col += 1
    xi_cost = float((xi * cost_t).sum().item())
    best_u, best_v, best_pi, best_e = -float("inf"), -float("inf"), prior.clone(), comparators[0]
    for e in comparators:
        Pe, ce = liks[e], float(cost_t[e].item())
        for rho in product(range(J), repeat=Pe.shape[1]):
            c[:K] = (loss[list(rho), :] * Pe.T).sum(dim=0)
            x_lp, y_lp, _ = _solve_lp(c, G, b, 1, K)
            z = (-y_lp[2 + K:]).reshape(M, J).clamp_min(0.0)
            rs = z.sum(dim=1, keepdim=True)
            z = torch.where(rs > 0.0, z / rs.clamp_min(1e-300), prior.new_full((M, J), 1.0 / J))
            v, off = -c[:K], 0
            for d in active:
                P = liks[d]; yd = P.shape[1]
                v = v + float(xi[d].item()) * ((z[off:off + yd] @ loss) * P.T).sum(dim=0)
                off += yd
            u = float(worst_case_risk(v, prior, ambiguity="tv", radius=rad)["value"].item()) + xi_cost - ce
            best_u = max(best_u, u)
            pi = x_lp[:K].clamp_min(0.0); pi = pi / pi.sum()
            tv = 0.5 * float((pi - prior).abs().sum().item())
            pi = prior + (rad / tv) * (pi - prior) if tv > rad else pi
            val = sum(float(xi[d].item()) * _design_risk(pi, liks[d], loss, float(cost_t[d].item())) for d in active) - _design_risk(pi, Pe, loss, ce)
            if val > best_v:
                best_v, best_pi, best_e = val, pi, e
    return best_u, best_v, best_pi, best_e


def mixed_regret_design(
    prior: torch.Tensor, likelihood: list[torch.Tensor], utility: torch.Tensor, *,
    radius: float, cost: torch.Tensor | float = 0.0, tol: float = 1e-10, max_iter: int = 50,
) -> dict[str, torch.Tensor]:
    """Common-prior mixed-design minimax regret over a TV ball (§353 cutting plane).

    ``prior`` is the feasible worst-case witness at ``weights``; ``pairwise`` and ``pure_regret`` are conditional
    optimal-value estimates from the same per-comparator LP. CONDITIONAL: float64, not outward-rounded.
    """
    if (not isinstance(prior, torch.Tensor) or prior.ndim != 1 or prior.shape[0] < 1
            or not isinstance(utility, torch.Tensor) or utility.ndim != 2 or utility.dtype != torch.float64
            or utility.device != prior.device or utility.shape[0] < 1 or utility.shape[1] != prior.shape[0]
            or not bool(torch.isfinite(utility).all())
            or isinstance(radius, bool) or not isinstance(radius, (int, float)) or radius < 0.0 or radius != radius or radius == float("inf")):
        raise ValueError("invalid prior, utility, or radius")
    dev, K = prior.device, prior.shape[0]
    _check_simplex(prior, "prior", 0, dev)
    if not isinstance(likelihood, list) or len(likelihood) < 2:
        raise ValueError("likelihood must be a list of D >= 2 tensors of shape (K, Y_d)")
    for idx, P in enumerate(likelihood):
        if not isinstance(P, torch.Tensor) or P.ndim != 2 or P.shape[0] != K or P.shape[1] < 1:
            raise ValueError(f"likelihood[{idx}] must have shape ({K}, Y_d) with Y_d >= 1")
        _check_simplex(P, f"likelihood[{idx}]", 1, dev)
    D, rad = len(likelihood), float(radius)
    cost_t = (prior.new_full((D,), float(cost)) if isinstance(cost, (int, float)) and not isinstance(cost, bool)
              else (cost.expand(D) if cost.ndim == 0 else cost) if isinstance(cost, torch.Tensor) and cost.dtype == torch.float64 and cost.device == dev and cost.ndim in (0, 1)
              else None)
    if cost_t is None or cost_t.shape != (D,) or not bool(torch.isfinite(cost_t).all()):
        raise ValueError(f"cost must be finite float or float64 tensor of shape () or ({D},)")
    loss = utility.amax(dim=0, keepdim=True) - utility
    W = prior.new_zeros((D, D))
    for d in range(D):
        ed = prior.new_zeros(D); ed[d] = 1.0
        for e in range(D):
            if e != d: W[d, e] = _regret_oracle(prior, likelihood, loss, cost_t, ed, rad, [e])[0]
    xi, U, L = prior.new_full((D,), 1.0 / D), float("inf"), 0.0
    xi_hat, pi_hat, cuts, all_e = xi.clone(), prior.clone(), [], list(range(D))
    for it in range(1, max_iter + 1):
        u_t, _, pi_t, e_t = _regret_oracle(prior, likelihood, loss, cost_t, xi, rad, all_e)
        if u_t < U: U, xi_hat, pi_hat = u_t, xi.clone(), pi_t.clone()
        fe = _design_risk(pi_t, likelihood[e_t], loss, float(cost_t[e_t].item()))
        cuts.append(prior.new_tensor([_design_risk(pi_t, likelihood[d], loss, float(cost_t[d].item())) - fe for d in range(D)]))
        R = torch.stack(cuts)
        S, m_sh = R.shape[0], min(0.0, float(R.min().item())) - 1.0
        cm, Gm, bm = prior.new_zeros(D + 1 + S), prior.new_zeros((S, D + 1 + S)), prior.new_full((1 + S,), m_sh)
        cm[D], bm[0] = 1.0, 1.0
        Gm[:, :D], Gm[:, D], Gm[:, D + 1:] = R, -1.0, torch.eye(S, dtype=torch.float64, device=dev)
        xm, ym, _ = _solve_lp(cm, Gm, bm, 1, D)
        xi = xm[:D].clamp_min(0.0); xi = xi / xi.sum()
        mu = (-ym[1:]).clamp_min(0.0)
        if float(mu.sum().item()) > 0.0: L = max(L, float(((mu / mu.sum()) @ R).min().item()))
        if U - L <= float(tol): break
    return {"weights": xi_hat, "upper": prior.new_tensor(U), "lower": prior.new_tensor(L), "pure_regret": W.amax(dim=1),
            "pairwise": W, "prior": pi_hat, "iterations": torch.tensor(it, dtype=torch.int64, device=dev)}
