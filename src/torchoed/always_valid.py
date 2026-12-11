"""Mixture-SPRT always-valid p-values and confidence sequences (§216)."""

import torch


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
