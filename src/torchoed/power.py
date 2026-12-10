"""Exact two-sided power and sample size for means and proportions (P10)."""

import torch

from .information import _coefficient_power


def _is_finite(x: float) -> bool:
    return not isinstance(x, bool) and isinstance(x, (int, float)) and bool(torch.isfinite(torch.tensor(float(x))))


def cohen_h(p1: float, p2: float) -> float:
    """Cohen's arcsine effect size 2*asin(sqrt(p1)) - 2*asin(sqrt(p2))."""
    if not (_is_finite(p1) and _is_finite(p2) and 0.0 <= p1 <= 1.0 and 0.0 <= p2 <= 1.0):
        raise ValueError("p1 and p2 must be finite in [0, 1]")
    t1 = torch.tensor(float(p1), dtype=torch.float64)
    t2 = torch.tensor(float(p2), dtype=torch.float64)
    return float((2.0 * (torch.asin(torch.sqrt(t1)) - torch.asin(torch.sqrt(t2)))).item())


def power_means(
    d: float, n: int | None = None, *, alpha: float = 0.05,
    power: float | None = None, kind: str = "two-sample",
) -> dict[str, float | int]:
    """Exact two-sided t-test power or minimum integer sample size."""
    if (n is None) == (power is None) or kind not in ("two-sample", "one-sample", "paired"):
        raise ValueError("provide exactly one of n or power, and valid kind")
    if not (_is_finite(d) and _is_finite(alpha) and 0.0 < alpha < 1.0):
        raise ValueError("d must be finite and alpha in (0, 1)")

    def _eval(nv: int) -> tuple[float, int, float]:
        df = 2 * nv - 2 if kind == "two-sample" else nv - 1
        lam = (d * d * nv * 0.5) if kind == "two-sample" else (d * d * nv)
        pw = float(_coefficient_power(torch.tensor([lam], dtype=torch.float64), df, float(alpha), r=1).item())
        return pw, df, lam

    if n is not None:
        if type(n) is not int or n < 2:
            raise ValueError("n must be an integer >= 2")
        nv = n
    else:
        assert power is not None
        if not (_is_finite(power) and alpha < power < 1.0) or d == 0.0:
            raise ValueError("require non-zero d and alpha < power < 1")
        if _eval(2)[0] >= power:
            nv = 2
        else:
            lo, hi = 2, 4
            while _eval(hi)[0] < power:
                lo, hi = hi, hi * 2
            while hi - lo > 1:
                mid = (lo + hi) // 2
                lo, hi = (lo, mid) if _eval(mid)[0] >= power else (mid, hi)
            nv = hi
    pw, df, lam = _eval(nv)
    return {"n": nv, "power": pw, "df": df, "noncentrality": lam}


def power_proportions(
    h: float, n: float | None = None, *, alpha: float = 0.05,
    power: float | None = None, kind: str = "two-sample",
) -> dict[str, float]:
    """Two-sided proportions power or continuous sample size via Cohen's h."""
    if (n is None) == (power is None) or kind not in ("two-sample", "one-sample"):
        raise ValueError("provide exactly one of n or power, and valid kind")
    if not (_is_finite(h) and _is_finite(alpha) and 0.0 < alpha < 1.0):
        raise ValueError("h must be finite and alpha in (0, 1)")
    z = float(torch.special.ndtri(torch.tensor(1.0 - 0.5 * float(alpha), dtype=torch.float64)).item())
    scale = 0.5 if kind == "two-sample" else 1.0

    def _eval(nv: float) -> float:
        s = abs(float(h)) * ((nv * scale) ** 0.5)
        return float((torch.special.ndtr(torch.tensor(s - z, dtype=torch.float64))
                      + torch.special.ndtr(torch.tensor(-s - z, dtype=torch.float64))).item())

    if n is not None:
        if not _is_finite(n) or n <= 0.0:
            raise ValueError("n must be finite > 0")
        nv = float(n)
    else:
        assert power is not None
        if not (_is_finite(power) and alpha < power < 1.0) or h == 0.0:
            raise ValueError("require non-zero h and alpha < power < 1")
        lo, hi = 0.0, 1.0
        while _eval(hi) < power:
            lo, hi = hi, hi * 2.0
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if _eval(mid) >= power else (mid, hi)
            if hi - lo <= 1e-13 * max(1.0, hi):
                break
        nv = 0.5 * (lo + hi)
    return {"n": nv, "n_ceil": float(torch.ceil(torch.tensor(nv, dtype=torch.float64)).item()), "power": _eval(nv)}
