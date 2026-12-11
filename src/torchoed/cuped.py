"""Exact ANCOVA/CUPED power, sample size, and OLS regression-adjusted estimator (docs/P10_GATE.md §218)."""

import torch

from .analysis import _f_survival
from .information import _coefficient_power


def _is_finite_real(val: float) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and val == val and abs(float(val)) != float("inf")


def _gauss_legendre_01(nodes: int) -> tuple[torch.Tensor, torch.Tensor]:
    j = torch.arange(1, nodes, dtype=torch.float64)
    off = j / torch.sqrt(4.0 * j * j - 1.0)
    J = torch.diag(off, 1) + torch.diag(off, -1)
    evals, evecs = torch.linalg.eigh(J)
    return 0.5 * (evals + 1.0), evecs[0].square()


def ancova_power(
    delta: float,
    n: int | None = None,
    *,
    k: int = 1,
    r2: float = 0.0,
    sigma_y: float = 1.0,
    alpha: float = 0.05,
    power: float | None = None,
    nodes: int = 128,
) -> dict[str, int | float]:
    """Exact unconditional ANCOVA/CUPED power or minimal equal-arm sample size (docs/P10_GATE.md §218 (b)–(e))."""
    if not _is_finite_real(delta) or not _is_finite_real(sigma_y) or sigma_y <= 0.0:
        raise ValueError("delta must be finite and sigma_y must be finite and positive")
    if isinstance(k, bool) or not isinstance(k, int) or k < 0 or isinstance(nodes, bool) or not isinstance(nodes, int) or nodes < 1:
        raise ValueError("k must be int >= 0 and nodes must be int >= 1")
    if not _is_finite_real(r2) or not (0.0 <= float(r2) < 1.0) or (k == 0 and float(r2) != 0.0) or not _is_finite_real(alpha) or not (0.0 < float(alpha) < 1.0):
        raise ValueError("invalid r2 or alpha")
    if (n is None) == (power is None):
        raise ValueError("provide exactly one of n or power")

    n_min = 2 if k == 0 else max(2, (k + 5) // 2)
    if n is not None:
        if isinstance(n, bool) or not isinstance(n, int) or n < n_min:
            raise ValueError(f"n must be an integer >= {n_min}")
    elif not _is_finite_real(power) or not (float(alpha) < float(power) < 1.0) or float(delta) == 0.0:
        raise ValueError("power must be in (alpha, 1) with nonzero delta")

    sigma_e2, d2 = float(sigma_y) ** 2 * (1.0 - float(r2)), float(delta) ** 2
    s_nodes, w_nodes = _gauss_legendre_01(nodes) if k > 0 else (torch.empty(0), torch.empty(0))
    u_nodes = s_nodes.pow(2.0 / k) if k > 0 else torch.empty(0)
    log1m_u = torch.log1p(-u_nodes) if k > 0 else torch.empty(0)
    log_gamma_half_k = float(torch.lgamma(torch.tensor(0.5 * k, dtype=torch.float64))) if k > 0 else 0.0

    def _eval_power(r_arm: int) -> float:
        N, a = 2 * r_arm, 2.0 / r_arm
        df = N - k - 2
        if k == 0:
            lam = torch.tensor([d2 / (sigma_e2 * a)], dtype=torch.float64)
            return float(_coefficient_power(lam, df, float(alpha), r=1).item())
        b = 0.5 * (N - k - 1)
        log_beta = log_gamma_half_k + float(torch.lgamma(torch.tensor(b, dtype=torch.float64)) - torch.lgamma(torch.tensor(0.5 * k + b, dtype=torch.float64)))
        dens = (2.0 / k) * torch.exp((b - 1.0) * log1m_u - log_beta)
        lam = (d2 / (sigma_e2 * a)) * (1.0 - u_nodes)
        return float((w_nodes * dens * _coefficient_power(lam, df, float(alpha), r=1)).sum().item())

    if n is not None:
        n_opt, pwr = n, _eval_power(n)
    else:
        target = float(power)  # type: ignore[arg-type]
        if _eval_power(n_min) >= target:
            n_opt = n_min
        else:
            lo, hi = n_min, n_min * 2
            while _eval_power(hi) < target:
                lo, hi = hi, hi * 2
            while hi - lo > 1:
                mid = (lo + hi) // 2
                lo, hi = (lo, mid) if _eval_power(mid) >= target else (mid, hi)
            n_opt = hi
        pwr = _eval_power(n_opt)

    N = 2 * n_opt
    vf = 1.0 if k == 0 else (N - 3.0) / (N - k - 3.0)
    return {"n": n_opt, "power": pwr, "df": N - k - 2, "variance_factor": vf, "cuped_variance": sigma_e2 * (2.0 / n_opt)}


def cuped_estimate(y: torch.Tensor, treatment: torch.Tensor, X: torch.Tensor) -> dict[str, torch.Tensor | float | int]:
    """Pooled-slope ANCOVA/CUPED OLS estimator ``y ~ 1 + T + X`` (docs/P10_GATE.md §218 (b))."""
    if (
        not isinstance(y, torch.Tensor) or not isinstance(treatment, torch.Tensor) or not isinstance(X, torch.Tensor)
        or y.ndim != 1 or treatment.ndim != 1 or X.ndim not in (1, 2)
        or y.shape[0] != treatment.shape[0] or y.shape[0] != X.shape[0]
        or y.dtype != torch.float64 or treatment.dtype != torch.float64 or X.dtype != torch.float64
        or y.device != treatment.device or y.device != X.device
        or not bool(torch.isfinite(y).all()) or not bool(torch.isfinite(X).all())
        or not bool(((treatment == 0.0) | (treatment == 1.0)).all())
    ):
        raise ValueError("y, treatment (in {0, 1}), and X must be finite float64 tensors of matching length")
    X2 = X.unsqueeze(1) if X.ndim == 1 else X
    N, k = int(X2.shape[0]), int(X2.shape[1])
    df = N - k - 2
    if df < 1 or float(treatment.sum().item()) in (0.0, float(N)):
        raise ValueError("require both treatment arms present and N > k + 2")

    Z = torch.cat((torch.ones((N, 1), dtype=torch.float64, device=y.device), treatment.unsqueeze(1), X2), dim=1)
    coef = torch.linalg.lstsq(Z, y).solution
    rss = float((y - Z @ coef).square().sum().item())
    ztz_inv = torch.linalg.inv(Z.T @ Z)
    effect = float(coef[1].item())
    se = (max(0.0, rss / df * float(ztz_inv[1, 1].item()))) ** 0.5
    t_stat = effect / se if se > 0.0 else (float("inf") if effect != 0.0 else 0.0)
    p_val = float(_f_survival(torch.tensor(t_stat * t_stat, dtype=torch.float64, device=y.device), 1, df).item())
    return {"effect": effect, "se": se, "df": df, "t": t_stat, "p_value": p_val, "slope": coef[2:]}
