"""Group-sequential one-sided efficacy boundaries, power, and inflation (§213)."""

import torch

_INV_SQRT_2PI = (2.0 * torch.pi) ** -0.5


def _phi(x: torch.Tensor) -> torch.Tensor:
    return _INV_SQRT_2PI * torch.exp(-0.5 * x * x)


def _gl_rule(n_nodes: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    i = torch.arange(1, n_nodes, dtype=torch.float64, device=device)
    beta = i / torch.sqrt(4.0 * i * i - 1.0)
    nodes, vecs = torch.linalg.eigh(torch.diag(beta, 1) + torch.diag(beta, -1))
    return nodes, 2.0 * vecs[0] * vecs[0]


def _check_t(t: torch.Tensor) -> None:
    if (
        t.ndim != 1 or t.dtype != torch.float64 or t.shape[0] < 1 or not bool(torch.isfinite(t).all())
        or float(t[0]) <= 0.0 or abs(float(t[-1]) - 1.0) > 1e-12
        or (t.shape[0] > 1 and bool(torch.any(t[1:] <= t[:-1])))
    ):
        raise ValueError("information_fractions must be strictly increasing float64 in (0, 1] ending at 1")


def _spend(t: torch.Tensor, alpha: float, spending: str, gamma: float | None) -> torch.Tensor:
    dev = t.device
    if spending == "OF":
        z = torch.special.ndtri(torch.tensor(1.0 - 0.5 * alpha, dtype=torch.float64, device=dev))
        return 2.0 * (1.0 - torch.special.ndtr(z / torch.sqrt(t)))
    if spending == "P":
        e = torch.exp(torch.tensor(1.0, dtype=torch.float64, device=dev))
        return alpha * torch.log(1.0 + (e - 1.0) * t)
    if spending == "HSD":
        if gamma is None or gamma == 0.0 or not torch.isfinite(torch.tensor(float(gamma))):
            raise ValueError("spending='HSD' requires finite non-zero gamma")
        g = torch.tensor(float(gamma), dtype=torch.float64, device=dev)
        return alpha * (1.0 - torch.exp(-g * t)) / (1.0 - torch.exp(-g))
    raise ValueError("spending must be 'OF', 'P', or 'HSD'")


def group_sequential_bounds(
    information_fractions: torch.Tensor, alpha: float = 0.025, spending: str = "OF",
    *, gamma: float | None = None, n_nodes: int = 128, truncation: float = 10.0,
) -> dict[str, torch.Tensor]:
    """One-sided group-sequential efficacy boundaries by alpha spending (§213 (a)-(b))."""
    _check_t(information_fractions)
    if not (0.0 < alpha < 0.5):
        raise ValueError("alpha must lie in (0, 0.5)")
    t, dev, k_cnt = information_fractions, information_fractions.device, information_fractions.shape[0]
    a_cum = _spend(t, alpha, spending, gamma)
    gl_x, gl_w = _gl_rule(n_nodes, dev)
    bounds = torch.empty((k_cnt,), dtype=torch.float64, device=dev)
    c1 = float(torch.special.ndtri(1.0 - a_cum[0]).item()) if float(a_cum[0]) > 0.0 else float("inf")
    bounds[0] = c1
    up = min(c1, truncation)
    u = 0.5 * (up + truncation) * gl_x + 0.5 * (up - truncation)
    wu = 0.5 * (up + truncation) * gl_w * _phi(u)
    for k in range(1, k_cnt):
        rho, vk = float(torch.sqrt(t[k - 1] / t[k])), float(torch.sqrt((t[k] - t[k - 1]) / t[k]))
        target = 1.0 - float(a_cum[k])
        if float(a_cum[k] - a_cum[k - 1]) <= 0.0:
            ck = float("inf")
        else:
            lo, hi = -truncation, 12.0
            while float((wu * torch.special.ndtr((hi - rho * u) / vk)).sum()) < target:
                hi *= 2.0
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if float((wu * torch.special.ndtr((mid - rho * u) / vk)).sum()) < target else (lo, mid)
                if hi - lo <= 1e-13:
                    break
            ck = 0.5 * (lo + hi)
        bounds[k] = ck
        if k + 1 < k_cnt:
            up = min(ck, truncation)
            z = 0.5 * (up + truncation) * gl_x + 0.5 * (up - truncation)
            u, wu = z, 0.5 * (up + truncation) * gl_w * ((_phi((z[:, None] - rho * u[None, :]) / vk) / vk) @ wu)
    inc = group_sequential_power(bounds, t, 0.0, n_nodes=n_nodes, truncation=truncation)["crossing"]
    assert isinstance(inc, torch.Tensor)
    return {"bounds": bounds, "cumulative_alpha": torch.cumsum(inc, dim=0), "increments": inc}


def group_sequential_power(
    bounds: torch.Tensor, information_fractions: torch.Tensor, drift: float,
    *, n_nodes: int = 128, truncation: float = 10.0,
) -> dict[str, torch.Tensor | float]:
    """Crossing probabilities, power, and d(power)/d(drift) via §213 (a)-(c)."""
    _check_t(information_fractions)
    if bounds.shape != information_fractions.shape or bounds.dtype != torch.float64:
        raise ValueError("bounds must match information_fractions shape and float64 dtype")
    t, dev, k_cnt, mu = information_fractions, information_fractions.device, information_fractions.shape[0], float(drift)
    s_prev = float(torch.special.ndtr(bounds[0] - mu * torch.sqrt(t[0])).item())
    cross = torch.empty((k_cnt,), dtype=torch.float64, device=dev)
    cross[0] = 1.0 - s_prev
    if k_cnt == 1:
        return {"power": float(cross[0]), "crossing": cross, "dpower_dmu": float((torch.sqrt(t[0]) * _phi(mu * torch.sqrt(t[0]) - bounds[0])).item())}
    gl_x, gl_w = _gl_rule(n_nodes, dev)
    m1 = mu * float(torch.sqrt(t[0]))
    a1, b1 = m1 - truncation, min(float(bounds[0]), m1 + truncation)
    hw = max(0.0, 0.5 * (b1 - a1))
    u = hw * gl_x + 0.5 * (a1 + b1)
    g, h, w_gl, dp = _phi(u - m1), float(torch.sqrt(t[0])) * (u - m1) * _phi(u - m1), hw * gl_w, 0.0
    for k in range(1, k_cnt):
        dt, st = float(t[k] - t[k - 1]), float(torch.sqrt(t[k]))
        rho, vk, shift = float(torch.sqrt(t[k - 1] / t[k])), float(torch.sqrt(dt / t[k])), mu * dt / st
        xi = (bounds[k] - rho * u - shift) / vk
        s_k = float((w_gl * g * torch.special.ndtr(xi)).sum())
        cross[k], s_prev = s_prev - s_k, s_k
        if k + 1 == k_cnt:
            dp = -float((w_gl * (h * torch.special.ndtr(xi) - g * (dt / (st * vk)) * _phi(xi))).sum())
        else:
            mk = mu * st
            ak, bk = mk - truncation, min(float(bounds[k]), mk + truncation)
            hw = max(0.0, 0.5 * (bk - ak))
            z = hw * gl_x + 0.5 * (ak + bk)
            diff = z[:, None] - rho * u[None, :] - shift
            kern = _phi(diff / vk) / vk
            u, g, h, w_gl = z, kern @ (w_gl * g), (kern @ (w_gl * h)) + st * ((diff * kern) @ (w_gl * g)), hw * gl_w
    return {"power": 1.0 - s_prev, "crossing": cross, "dpower_dmu": dp}


def group_sequential_inflation(
    bounds: torch.Tensor, information_fractions: torch.Tensor, alpha: float = 0.025,
    power: float = 0.9, *, n_nodes: int = 128, truncation: float = 10.0,
) -> float:
    """Information inflation factor I_K / I_fixed by bracketed Newton (§213 (c))."""
    if not (0.0 < alpha < 0.5) or not (alpha < power < 1.0):
        raise ValueError("require 0 < alpha < 0.5 and alpha < power < 1")
    z_sum = float(torch.special.ndtri(torch.tensor(1.0 - alpha, dtype=torch.float64)) + torch.special.ndtri(torch.tensor(power, dtype=torch.float64)))
    lo, hi = 0.0, max(1.0, 1.5 * z_sum)
    while float(group_sequential_power(bounds, information_fractions, hi, n_nodes=n_nodes, truncation=truncation)["power"]) < power:
        hi *= 2.0
    mu = min(max(z_sum, lo), hi)
    for _ in range(100):
        res = group_sequential_power(bounds, information_fractions, mu, n_nodes=n_nodes, truncation=truncation)
        err, dp = float(res["power"]) - power, float(res["dpower_dmu"])
        lo, hi = (mu, hi) if err < 0.0 else (lo, mu)
        if abs(err) <= 1e-13 or hi - lo <= 1e-13:
            break
        cand = mu - err / dp if dp > 0.0 else 0.5 * (lo + hi)
        mu = cand if lo < cand < hi else 0.5 * (lo + hi)
    return (mu / z_sum) ** 2
