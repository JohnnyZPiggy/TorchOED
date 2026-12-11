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


def _bisect_monotone(fn, target: float, lo: float, hi: float, *, increasing: bool) -> float:
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if (fn(mid) < target) == increasing else (lo, mid)
        if hi - lo <= 1e-13 * max(1.0, abs(lo), abs(hi)):
            break
    return 0.5 * (lo + hi)


def _prop_gl(
    gl_x: torch.Tensor, gl_w: torch.Tensor, u: torch.Tensor, w: torch.Tensor,
    lo: float, hi: float, rho: float, vk: float, shift: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if hi <= lo:
        return gl_x * 0.0, gl_w * 0.0
    hw = 0.5 * (hi - lo)
    z = hw * gl_x + 0.5 * (lo + hi)
    return z, hw * gl_w * ((_phi((z[:, None] - rho * u[None, :] - shift) / vk) / vk) @ w)


def group_sequential_futility(
    information_fractions: torch.Tensor, alpha: float = 0.025, beta: float = 0.1, *,
    efficacy: str = "OF", efficacy_gamma: float | None = None, futility: str = "HSD",
    futility_gamma: float | None = -2.0, binding: bool = False, n_nodes: int = 128, truncation: float = 10.0,
) -> dict[str, torch.Tensor | float]:
    """One-sided group-sequential efficacy and beta-spending futility bounds (§223, docs/P10_GATE.md).

    Binding uniqueness is not proved (final mu bracket reported). Float64 quadrature values, no interval certificate.
    """
    _check_t(information_fractions)
    t, dev, k_cnt = information_fractions, information_fractions.device, int(information_fractions.shape[0])
    if k_cnt < 2 or not (0.0 < alpha < 0.5) or not (0.0 < beta < 0.5):
        raise ValueError("require K >= 2 and alpha, beta in (0, 0.5)")
    a_cum, b_cum = _spend(t, alpha, efficacy, efficacy_gamma), _spend(t, beta, futility, futility_gamma)
    da = torch.cat([a_cum[:1], a_cum[1:] - a_cum[:-1]])
    db = torch.cat([b_cum[:1], b_cum[1:] - b_cum[:-1]])
    gl_x, gl_w, st = _gl_rule(n_nodes, dev)[0], _gl_rule(n_nodes, dev)[1], torch.sqrt(t).tolist()
    rhos = [float(torch.sqrt(t[k - 1] / t[k])) for k in range(1, k_cnt)]
    vks = [float(torch.sqrt((t[k] - t[k - 1]) / t[k])) for k in range(1, k_cnt)]
    dts = [float(t[k] - t[k - 1]) for k in range(1, k_cnt)]
    da_l, db_l = da.tolist(), db.tolist()
    fixed_c = group_sequential_bounds(t, alpha, efficacy, gamma=efficacy_gamma, n_nodes=n_nodes, truncation=truncation)["bounds"] if not binding else None

    def _eval_mu(mu: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, bool]:
        c, f = torch.empty((k_cnt,), dtype=torch.float64, device=dev), torch.empty((k_cnt,), dtype=torch.float64, device=dev)
        a_inc, b_inc = torch.zeros((k_cnt,), dtype=torch.float64, device=dev), torch.zeros((k_cnt,), dtype=torch.float64, device=dev)
        c0 = float(fixed_c[0]) if fixed_c is not None else (float(torch.special.ndtri(1.0 - da[0]).item()) if da_l[0] > 0.0 else float("inf"))
        m0 = mu * st[0]
        f0 = m0 + float(torch.special.ndtri(db[0]).item()) if db_l[0] > 0.0 else float("-inf")
        if f0 > c0:
            return c, f, a_inc, b_inc, -1.0, False
        c[0], f[0], a_inc[0], b_inc[0] = c0, f0, da_l[0], db_l[0]
        lo0, hi0 = (max(f0, -truncation) if binding else -truncation), min(c0, truncation)
        hw0 = max(0.0, 0.5 * (hi0 - lo0))
        u0 = hw0 * gl_x + 0.5 * (lo0 + hi0)
        w0 = hw0 * gl_w * _phi(u0)
        lo1, hi1 = max(f0, m0 - truncation), min(c0, m0 + truncation)
        hw1 = max(0.0, 0.5 * (hi1 - lo1))
        u1 = hw1 * gl_x + 0.5 * (lo1 + hi1)
        w1 = hw1 * gl_w * _phi(u1 - m0)
        for k in range(1, k_cnt):
            rho, vk, shift = rhos[k - 1], vks[k - 1], mu * dts[k - 1] / st[k]
            if fixed_c is not None:
                ck = float(fixed_c[k])
            elif da_l[k] <= 0.0:
                ck = float("inf")
            else:
                if float(w0.sum()) <= da_l[k]:
                    return c, f, a_inc, b_inc, 1.0, False
                hi_c = 12.0
                while float((w0 * torch.special.ndtr((rho * u0 - hi_c) / vk)).sum()) > da_l[k]:
                    hi_c *= 2.0
                ck = _bisect_monotone(lambda x: float((w0 * torch.special.ndtr((rho * u0 - x) / vk)).sum()), da_l[k], -truncation, hi_c, increasing=False)
            c[k], a_inc[k] = ck, float((w0 * torch.special.ndtr((rho * u0 - ck) / vk)).sum())
            fk_mass = float((w1 * torch.special.ndtr((ck - rho * u1 - shift) / vk)).sum())
            if k == k_cnt - 1:
                f[k], b_inc[k] = ck, fk_mass
                return c, f, a_inc, b_inc, fk_mass - db_l[k], True
            if db_l[k] <= 0.0:
                fk = float("-inf")
            else:
                if fk_mass < db_l[k]:
                    return c, f, a_inc, b_inc, -1.0, False
                lo_f = min(ck - 1.0, mu * st[k] - truncation)
                while float((w1 * torch.special.ndtr((lo_f - rho * u1 - shift) / vk)).sum()) > db_l[k]:
                    lo_f -= truncation
                fk = _bisect_monotone(lambda x: float((w1 * torch.special.ndtr((x - rho * u1 - shift) / vk)).sum()), db_l[k], lo_f, ck, increasing=True)
            f[k], b_inc[k] = fk, float((w1 * torch.special.ndtr((fk - rho * u1 - shift) / vk)).sum())
            u0, w0 = _prop_gl(gl_x, gl_w, u0, w0, max(fk, -truncation) if binding else -truncation, min(ck, truncation), rho, vk, 0.0)
            mk = mu * st[k]
            u1, w1 = _prop_gl(gl_x, gl_w, u1, w1, max(fk, mk - truncation), min(ck, mk + truncation), rho, vk, shift)
        raise RuntimeError("unreachable")

    z_sum = float(torch.special.ndtri(torch.tensor(1.0 - alpha, dtype=torch.float64)) + torch.special.ndtri(torch.tensor(1.0 - beta, dtype=torch.float64)))
    lo, hi = 0.5 * z_sum, 3.0 * z_sum
    for _ in range(20):
        if (r_lo := _eval_mu(lo))[5] and r_lo[4] >= 0.0:
            break
        lo *= 0.5
    for _ in range(20):
        if (not (r_hi := _eval_mu(hi))[5]) or r_hi[4] <= 0.0:
            break
        hi *= 2.0
    if not (_eval_mu(lo)[5] and _eval_mu(lo)[4] >= 0.0) or (_eval_mu(hi)[5] and _eval_mu(hi)[4] > 0.0):
        raise ValueError("could not bracket group-sequential futility root")
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        g_mid, ok_mid = _eval_mu(mid)[4:]
        lo, hi = (mid, hi) if (ok_mid and g_mid > 0.0) else (lo, mid)
        if hi - lo <= 1e-12:
            break
    mu = 0.5 * (lo + hi)
    c, f, a_inc, b_inc, g_val, ok = _eval_mu(mu)
    if not ok or abs(g_val) > 1e-7:
        raise ValueError("infeasible group-sequential futility root")
    return {
        "efficacy": c, "futility": f, "drift": mu, "inflation": (mu / z_sum) ** 2,
        "alpha_increments": a_inc, "beta_increments": b_inc,
        "bracket": torch.tensor([lo, hi], dtype=torch.float64, device=dev),
    }
