"""Mixture-SPRT and exact Bernoulli always-valid p-values, confidence sequences, and planning (§216, §221, §224)."""

import torch
import torch.nn.functional as F


def _is_finite_real(val: float) -> bool:
    return (
        not isinstance(val, bool)
        and isinstance(val, (int, float))
        and val == val
        and abs(float(val)) != float("inf")
    )


def msprt_tau2(v: float, horizon: int, alpha: float = 0.05) -> float:
    """Fixed-horizon optimal mixing variance t* = v q* / horizon (§216 (d)).

    Solves q - log(1 + q) = 2 log(1 / alpha) by bisection after doubling the
    upper bracket from q = 1.
    """
    if not _is_finite_real(v) or v <= 0.0:
        raise ValueError("v must be finite and positive")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be an integer >= 1")
    if not _is_finite_real(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")

    target = float(-2.0 * torch.log(torch.tensor(float(alpha), dtype=torch.float64)))
    lo, hi = 0.0, 1.0
    while hi - float(torch.log1p(torch.tensor(hi, dtype=torch.float64))) < target:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid - float(torch.log1p(torch.tensor(mid, dtype=torch.float64))) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-15 * max(1.0, hi):
            break
    return float(v) * (0.5 * (lo + hi)) / horizon


def always_valid_test(
    x: torch.Tensor,
    *,
    v: float,
    theta0: float = 0.0,
    tau2: float | None = None,
    horizon: int | None = None,
    alpha: float = 0.05,
) -> dict[str, torch.Tensor | float | int | bool]:
    """Mixture-SPRT always-valid p-values and confidence sequences (§216).

    Validity under continuous monitoring requires independent increments with
    sub-Gaussian variance proxy ``v`` (e.g. ``v = sigma^2`` for Gaussian,
    ``v = 0.25`` for one Bernoulli stream, ``v = 0.5`` for a difference of two
    independent Bernoulli arms). A plug-in variance ``p_hat(1 - p_hat)`` is not
    valid under continuous monitoring.
    """
    if (
        not isinstance(x, torch.Tensor)
        or x.ndim != 1
        or x.dtype != torch.float64
        or not bool(torch.isfinite(x).all())
    ):
        raise ValueError("x must be a finite 1-D float64 tensor")
    if not _is_finite_real(v) or v <= 0.0:
        raise ValueError("v must be finite and positive")
    if not _is_finite_real(theta0):
        raise ValueError("theta0 must be finite")
    if not _is_finite_real(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    if (tau2 is None) == (horizon is None):
        raise ValueError("provide exactly one of tau2 or horizon")
    if tau2 is not None:
        if not _is_finite_real(tau2) or tau2 <= 0.0:
            raise ValueError("tau2 must be finite and positive")
        t = float(tau2)
    else:
        t = msprt_tau2(v, horizon, alpha)  # type: ignore[arg-type]

    n = x.numel()
    dev = x.device
    v_f = float(v)
    thresh = float(-torch.log(torch.tensor(float(alpha), dtype=torch.float64)))

    counts = torch.arange(n + 1, device=dev, dtype=torch.float64)
    s = torch.zeros(n + 1, device=dev, dtype=torch.float64)
    if n > 0:
        torch.cumsum(x - theta0, dim=0, out=s[1:])

    nt = counts * t
    log1p_term = torch.log1p(nt / v_f)
    log_lambda = -0.5 * log1p_term + t * (s * s) / (2.0 * v_f * (v_f + nt))
    p_value = torch.exp(-torch.cummax(log_lambda, dim=0).values).clamp(max=1.0)

    radius = torch.full((n + 1,), float("inf"), device=dev, dtype=torch.float64)
    raw_lo = torch.full((n + 1,), float("-inf"), device=dev, dtype=torch.float64)
    raw_hi = torch.full((n + 1,), float("inf"), device=dev, dtype=torch.float64)
    if n > 0:
        c1 = counts[1:]
        r1 = torch.sqrt(
            2.0 * v_f * (v_f + nt[1:]) / (c1 * c1 * t) * (thresh + 0.5 * log1p_term[1:])
        )
        xbar = torch.cumsum(x, dim=0) / c1
        radius[1:] = r1
        raw_lo[1:] = xbar - r1
        raw_hi[1:] = xbar + r1

    lower = torch.cummax(raw_lo, dim=0).values
    upper = torch.cummin(raw_hi, dim=0).values
    hits = torch.nonzero(log_lambda >= thresh, as_tuple=False)
    stop = int(hits[0].item()) if hits.numel() > 0 else -1

    return {
        "log_lambda": log_lambda,
        "p_value": p_value,
        "radius": radius,
        "lower": lower,
        "upper": upper,
        "reject": stop >= 0,
        "stop": stop,
        "tau2": t,
    }


def always_valid_bernoulli(
    treatment: torch.Tensor,
    control: torch.Tensor,
    *,
    a: float = 1.0,
    alpha: float = 0.05,
) -> dict[str, torch.Tensor | int | bool]:
    """Exact Beta-mixture always-valid test and confidence sequence for two Bernoulli arms (§221).

    Uses only the signs of discordant pairs ``(1, 0)`` and ``(0, 1)`` (concordant pairs leave the
    martingale unchanged). The Beta(a, a) mixing parameter ``a`` must be fixed before seeing data.
    """
    if (
        treatment.ndim != 1 or control.ndim != 1 or treatment.shape != control.shape
        or treatment.dtype != torch.float64 or control.dtype != torch.float64
        or not bool(((treatment == 0.0) | (treatment == 1.0)).all())
        or not bool(((control == 0.0) | (control == 1.0)).all())
    ):
        raise ValueError("treatment and control must be 1-D float64 tensors of equal length with values in {0, 1}")
    if a <= 0.0 or a != a or a == float("inf"):
        raise ValueError("a must be finite and positive")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")

    n, dev, af = treatment.numel(), treatment.device, float(a)
    log_alpha, log2 = torch.tensor([float(alpha), 2.0], dtype=torch.float64).log().tolist()
    thresh = -log_alpha
    discordant = torch.zeros(n + 1, device=dev, dtype=torch.int64)
    positive = torch.zeros(n + 1, device=dev, dtype=torch.int64)
    is_disc = treatment != control
    if n > 0:
        torch.cumsum(is_disc.to(torch.int64), dim=0, out=discordant[1:])
        torch.cumsum(((treatment == 1.0) & (control == 0.0)).to(torch.int64), dim=0, out=positive[1:])

    D, x = discordant.to(torch.float64), positive.to(torch.float64)
    y = D - x
    lg_a, lg_2a = torch.tensor([af, 2.0 * af], dtype=torch.float64).lgamma().tolist()
    log_b_aa = 2.0 * lg_a - lg_2a
    log_lambda = D * log2 + torch.lgamma(af + x) + torch.lgamma(af + y) - torch.lgamma(2.0 * af + D) - log_b_aa
    log_lambda[0] = 0.0
    p_value = torch.exp(-torch.cummax(log_lambda, dim=0).values).clamp(max=1.0)
    hits = torch.nonzero(log_lambda >= thresh, as_tuple=False)
    stop = int(hits[0].item()) if hits.numel() > 0 else -1

    raw_lo = torch.zeros(n + 1, device=dev, dtype=torch.float64)
    raw_hi = torch.ones(n + 1, device=dev, dtype=torch.float64)
    disc_idx = torch.nonzero(is_disc, as_tuple=False).flatten() + 1
    if disc_idx.numel() > 0:
        xd, yd, Dd = x[disc_idx], y[disc_idx], D[disc_idx]
        cd = log_lambda[disc_idx] - Dd * log2 - thresh
        bound = max(40.0, thresh + 20.0)
        z_mode = torch.where((xd > 0.0) & (yd > 0.0), torch.log(xd.clamp_min(1.0) / yd.clamp_min(1.0)), 0.0)
        lo = torch.stack((torch.full_like(xd, -bound), torch.where(xd > 0.0, z_mode, -bound)))
        hi = torch.stack((torch.where(yd > 0.0, z_mode, bound), torch.full_like(xd, bound)))
        is_upper = torch.tensor([[False], [True]], device=dev)
        for _ in range(200):
            mid = (lo + hi).mul_(0.5)
            move_lo = ((cd - xd * mid - Dd * F.logsigmoid(-mid)) > 0.0) ^ is_upper
            lo = torch.where(move_lo, mid, lo)
            hi = torch.where(move_lo, hi, mid)
        sig = torch.sigmoid(0.5 * (lo + hi))
        raw_lo[disc_idx] = torch.where(xd == 0.0, 0.0, sig[0])
        raw_hi[disc_idx] = torch.where(yd == 0.0, 1.0, sig[1])

    pi_lower, pi_upper = torch.cummax(raw_lo, dim=0).values, torch.cummin(raw_hi, dim=0).values
    return {
        "log_lambda": log_lambda, "p_value": p_value,
        "discordant": discordant, "positive": positive,
        "pi_lower": pi_lower, "pi_upper": pi_upper,
        "delta_lower": (2.0 * pi_lower - 1.0).clamp(max=0.0),
        "delta_upper": (2.0 * pi_upper - 1.0).clamp(min=0.0),
        "stop": stop, "reject": stop >= 0,
    }


def always_valid_bernoulli_plan(
    p_treatment: float,
    p_control: float,
    *,
    n: int | None = None,
    power: float | None = None,
    a: float = 1.0,
    alpha: float = 0.05,
) -> dict[str, float | int]:
    """Power, sample size, and expected stopping in pairs for ``always_valid_bernoulli`` (§224).

    Uses the §221 (e) discordant-pair survival recursion and §224 (a)-(c) identities.
    The Beta(a, a) mixing parameter ``a`` must be fixed before seeing data (§224 (d)).
    """
    if not _is_finite_real(p_treatment) or not (0.0 <= p_treatment <= 1.0):
        raise ValueError("p_treatment must be finite and in [0, 1]")
    if not _is_finite_real(p_control) or not (0.0 <= p_control <= 1.0):
        raise ValueError("p_control must be finite and in [0, 1]")
    if (n is None) == (power is None):
        raise ValueError("provide exactly one of n or power")
    if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n < 0):
        raise ValueError("n must be an integer >= 0")
    if power is not None and (not _is_finite_real(power) or not (0.0 < power < 1.0)):
        raise ValueError("power must be finite and in (0, 1)")
    if not _is_finite_real(a) or a <= 0.0:
        raise ValueError("a must be finite and positive")
    if not _is_finite_real(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be finite and in (0, 1)")

    pt, pc = float(p_treatment), float(p_control)
    r_pos, r_neg = pt * (1.0 - pc), pc * (1.0 - pt)
    q = r_pos + r_neg
    pi = r_pos / q if q > 0.0 else float("nan")
    if power is not None:
        if q == 0.0:
            raise ValueError("target power is unattainable when q = 0 (no discordant pairs)")
        if pt == pc:
            raise ValueError("target power is unattainable when pi = 1/2 (p_treatment == p_control)")
    if q == 0.0:
        return {"q": 0.0, "pi": pi, "n": int(n), "power": 0.0, "expected_pairs": float(n)}  # type: ignore[arg-type]

    af = float(a)
    log2, log_alpha, log_q, log1m_q = torch.tensor(
        [2.0, float(alpha), q, max(1.0 - q, 1e-300)], dtype=torch.float64
    ).log().tolist()
    thresh = -log_alpha
    lg_a, lg_2a = torch.tensor([af, 2.0 * af], dtype=torch.float64).lgamma().tolist()
    log_b_aa = 2.0 * lg_a - lg_2a
    surv_s, band, lo = [1.0], torch.ones(1, dtype=torch.float64), 0

    def ensure_s(target_d: int) -> torch.Tensor:
        nonlocal band, lo
        while len(surv_s) <= target_d:
            d = len(surv_s)
            if band.numel() == 0:
                surv_s.append(0.0)
                continue
            nxt = torch.zeros(band.numel() + 1, dtype=torch.float64)
            nxt[:-1].add_(band, alpha=1.0 - pi)
            nxt[1:].add_(band, alpha=pi)
            x = torch.arange(lo, lo + nxt.numel(), dtype=torch.float64)
            lg_2ad = float(torch.lgamma(torch.tensor(2.0 * af + d, dtype=torch.float64)).item())
            log_lam = d * log2 + torch.lgamma(af + x) + torch.lgamma(af + (d - x)) - lg_2ad - log_b_aa
            keep = log_lam < thresh
            idx = torch.nonzero(keep, as_tuple=False).flatten()
            if idx.numel() == 0:
                band = torch.empty(0, dtype=torch.float64)
                surv_s.append(0.0)
            else:
                first, last = int(idx[0].item()), int(idx[-1].item())
                band = torch.where(keep, nxt, 0.0)[first : last + 1]
                lo += first
                surv_s.append(float(band.sum().item()))
        return torch.tensor(surv_s[: target_d + 1], dtype=torch.float64)

    def eval_n(m: int) -> tuple[float, torch.Tensor, torch.Tensor]:
        d_max = 0 if m <= 0 else (m if q >= 1.0 else min(m, int(m * q + 12.0 * (m * q * (1.0 - q)) ** 0.5 + 31.0)))
        s_vec = ensure_s(d_max)
        if q >= 1.0:
            w = torch.zeros(d_max + 1, dtype=torch.float64)
            w[m] = 1.0
        else:
            d = torch.arange(d_max + 1, dtype=torch.float64)
            mf = float(m)
            lg_m1 = float(torch.lgamma(torch.tensor(mf + 1.0, dtype=torch.float64)).item())
            w = torch.exp(
                lg_m1 - torch.lgamma(d + 1.0) - torch.lgamma(mf - d + 1.0)
                + d * log_q + (mf - d) * log1m_q
            )
        return 1.0 - float((w * s_vec).sum().item()), w, s_vec

    if n is not None:
        n_out = n
    else:
        target_p, hi = float(power), 1  # type: ignore[arg-type]
        while eval_n(hi)[0] < target_p:
            hi *= 2
        lo_n = hi // 2
        while lo_n + 1 < hi:
            mid = (lo_n + hi) // 2
            if eval_n(mid)[0] >= target_p:
                hi = mid
            else:
                lo_n = mid
        n_out = hi
    p_out, w, s_vec = eval_n(n_out)
    if n_out == 0:
        exp_pairs = 0.0
    elif q >= 1.0:
        exp_pairs = float(s_vec[:n_out].sum().item())
    else:
        tail = torch.flip(torch.cumsum(torch.flip(w[1:], dims=(0,)), dim=0), dims=(0,))
        m = min(n_out, tail.numel())
        exp_pairs = float((s_vec[:m] * tail[:m]).sum().item()) / q
    return {"q": q, "pi": pi, "n": int(n_out), "power": p_out, "expected_pairs": exp_pairs}


def always_valid_ttest(
    x: torch.Tensor,
    *,
    m: float = 0.0,
    g: float | None = None,
    effect: float | None = None,
    horizon: int | None = None,
    alpha: float = 0.05,
) -> dict[str, torch.Tensor | float | int | bool]:
    """Scale-invariant always-valid t-test and confidence sequence for unknown variance (§226).

    Valid for every unknown variance tau^2 > 0 under i.i.d. Gaussian observations; the mixing
    parameter ``g`` (or target ``effect`` and ``horizon``) must be fixed before seeing data.
    Uses shifted cumulative sums ``z = x - x[0]`` for a stable centred sum of squares W_n.
    """
    if not isinstance(x, torch.Tensor) or x.ndim != 1 or x.dtype != torch.float64:
        raise ValueError("x must be a 1-D float64 tensor")
    if not _is_finite_real(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    has_g = g is not None
    has_eh = effect is not None or horizon is not None
    if has_g == has_eh:
        raise ValueError("provide exactly one of g or (effect, horizon)")
    if has_g:
        if not _is_finite_real(g) or g <= 0.0:  # type: ignore[arg-type]
            raise ValueError("g must be finite and positive")
        g_val = float(g)  # type: ignore[arg-type]
    else:
        if effect is None or horizon is None or isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 2:
            raise ValueError("provide both effect and integer horizon >= 2")
        g_val = max(0.0, ((horizon - 1) * float(effect) ** 2 - 1.0) / horizon)
        if g_val <= 0.0:
            raise ValueError("no positive g maximizes the plug-in evidence at this horizon; choose g directly")

    n, dev = x.numel(), x.device
    log_alpha = float(torch.log(torch.tensor(float(alpha), dtype=torch.float64)).item())
    thresh = -log_alpha
    log_e = torch.zeros(n + 1, device=dev, dtype=torch.float64)
    radius = torch.full((n + 1,), float("inf"), device=dev, dtype=torch.float64)
    raw_lo = torch.full((n + 1,), float("-inf"), device=dev, dtype=torch.float64)
    raw_hi = torch.full((n + 1,), float("inf"), device=dev, dtype=torch.float64)
    if n > 0:
        k = torch.arange(1, n + 1, device=dev, dtype=torch.float64)
        e = x - float(m)
        s = torch.cumsum(e, dim=0)
        v = torch.cumsum(e * e, dim=0)
        a = 1.0 + k * g_val
        log_a = torch.log(a)
        pos_v = v > 0.0
        safe_v = torch.where(pos_v, v, torch.ones_like(v))
        log_e[1:] = torch.where(pos_v, -0.5 * log_a - 0.5 * k * torch.log1p(-g_val * s * s / (a * safe_v)), 0.0)

        z = x - x[0]
        sz = torch.cumsum(z, dim=0)
        vz = torch.cumsum(z * z, dim=0)
        dbar = x[0] + sz / k
        w = (vz - (sz * sz) / k).clamp_min(0.0)
        c = (a / (k * g_val)) * (-torch.expm1((2.0 / k) * (log_alpha - 0.5 * log_a)))
        fin = c < 1.0
        h_fin = torch.where(w > 0.0, torch.sqrt((w / k) * c / torch.where(fin, 1.0 - c, torch.ones_like(c))), 0.0)
        h = torch.where(fin, h_fin, float("inf"))
        radius[1:] = h
        raw_lo[1:] = torch.where(fin, dbar - h, float("-inf"))
        raw_hi[1:] = torch.where(fin, dbar + h, float("inf"))

    p_value = torch.exp(-torch.cummax(log_e, dim=0).values).clamp(max=1.0)
    lower = torch.cummax(raw_lo, dim=0).values
    upper = torch.cummin(raw_hi, dim=0).values
    hits = torch.nonzero(log_e >= thresh, as_tuple=False)
    stop = int(hits[0].item()) if hits.numel() > 0 else -1
    return {
        "log_e": log_e, "p_value": p_value,
        "lower": lower, "upper": upper, "radius": radius,
        "reject": stop >= 0, "stop": stop, "g": g_val,
    }
