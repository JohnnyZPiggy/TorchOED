"""Weighted-compound and epsilon-constraint D/A/I approximate designs (docs/P15_GATE.md §257)."""

import torch


def _finite(x: float) -> bool:
    return x == x and abs(x) != float("inf")


def _log(x: float) -> float:
    return float(torch.log(torch.tensor(x, dtype=torch.float64)).item())


def _log1p(x: float) -> float:
    return float(torch.log1p(torch.tensor(x, dtype=torch.float64)).item())


def _exp(x: float) -> float:
    return float(torch.exp(torch.tensor(x, dtype=torch.float64)).item())


def _eval_compound(F: torch.Tensor, xi: torch.Tensor, lam: tuple[float, float, float], W: torch.Tensor | None):
    p = F.shape[1]
    M = (F * xi[:, None]).T @ F
    L = torch.linalg.cholesky(0.5 * (M + M.T))
    Minv = torch.cholesky_inverse(L)
    FM = F @ Minv
    d, a, tr_minv = (FM * F).sum(dim=1), FM.square().sum(dim=1), Minv.diagonal().sum()
    psi = lam[0] * (d / p) + lam[1] * (a / tr_minv)
    ell_d, ell_a = 2.0 * L.diagonal().log().sum() / p, -tr_minv.log()
    if W is not None:
        tr_w = (W * Minv).sum()
        if lam[2] > 0.0:
            psi = psi + lam[2] * (((FM @ W) * FM).sum(dim=1) / tr_w)
        ell_i = -tr_w.log()
    else:
        ell_i = F.new_tensor(float("nan"))
    gap = max(0.0, _log1p(max(float(psi.max().item()) - 1.0, -1.0 + 1e-300)))
    return M, torch.stack((ell_d, ell_a, ell_i)), psi, gap


def compound_design(F: torch.Tensor, weights: tuple[float, float, float], *, W: torch.Tensor | None = None,
                    init: torch.Tensor | None = None, tol: float = 1e-10, max_iter: int = 20_000) -> dict[str, torch.Tensor | float | int | bool]:
    """Compute a weighted-compound D/A/I design and its §257 (b) duality gap certificate.

    Uses multiplicative updates without claiming convergence; float64 gaps are not outward-rounded.
    """
    if (not isinstance(F, torch.Tensor) or F.dtype != torch.float64 or F.ndim != 2
            or F.shape[1] < 1 or F.shape[0] < F.shape[1] or not bool(torch.isfinite(F).all())):
        raise ValueError("F must be finite float64 (m, p) with m >= p >= 1")
    lam = tuple(float(v) for v in weights)
    if len(lam) != 3 or any(not _finite(v) or v < 0.0 for v in lam) or abs(sum(lam) - 1.0) > 1e-12:
        raise ValueError("weights must be 3 nonnegative finite floats summing to 1")
    if lam[2] > 0.0:
        if (not isinstance(W, torch.Tensor) or W.dtype != torch.float64 or W.shape != (F.shape[1], F.shape[1])
                or not bool(torch.isfinite(W).all()) or not torch.allclose(W, W.T, atol=1e-12, rtol=1e-12)):
            raise ValueError("W must be a finite symmetric PSD nonzero float64 (p, p) tensor")
        ev = torch.linalg.eigvalsh(0.5 * (W + W.T))
        if float(ev.min().item()) < -1e-12 * max(1.0, float(ev.abs().max().item())) or float(ev.max().item()) <= 0.0:
            raise ValueError("W must be a finite symmetric PSD nonzero float64 (p, p) tensor")

    m = F.shape[0]
    xi = F.new_full((m,), 1.0 / m) if init is None else init.to(dtype=torch.float64, device=F.device).clone()
    M, objectives, psi, gap = _eval_compound(F, xi, lam, W)
    iters = 0
    while gap > tol and iters < max_iter:
        xi = xi * psi.clamp_min(0.0).sqrt()
        xi = xi / xi.sum()
        iters += 1
        M, objectives, psi, gap = _eval_compound(F, xi, lam, W)
    return {"weights": xi, "information": M, "objectives": objectives, "sensitivity": psi,
            "gap": gap, "certified": gap <= tol, "iterations": iters}


def epsilon_constraint_design(F: torch.Tensor, epsilon: float, *, tol: float = 1e-10,
                              max_iter: int = 20_000, bisection: int = 60) -> dict[str, torch.Tensor | float]:
    """Maximize D-efficiency subject to A-efficiency >= epsilon with the §257 (c) dual gap.

    Brackets and bisects log(mu) using compound_design; float64 gaps are not outward-rounded.
    """
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)) or not _finite(float(epsilon)) or not (0.0 < float(epsilon) < 1.0):
        raise ValueError("epsilon must satisfy 0 < epsilon < 1")
    res_a = compound_design(F, (0.0, 1.0, 0.0), tol=tol, max_iter=max_iter)
    r_a = float(res_a["objectives"][1].item())
    h = _log(float(epsilon)) + r_a
    if r_a - res_a["gap"] < h:
        raise ValueError("infeasible")
    res_d = compound_design(F, (1.0, 0.0, 0.0), tol=tol, max_iter=max_iter)
    ell_a_d = float(res_d["objectives"][1].item())
    if ell_a_d >= h:
        return {"weights": res_d["weights"], "information": res_d["information"], "objectives": res_d["objectives"],
                "mu": 0.0, "efficiency_A": _exp(ell_a_d - r_a), "gap": res_d["gap"]}

    def _solve(mu: float, prev: torch.Tensor) -> dict[str, torch.Tensor | float | int | bool]:
        return compound_design(F, (1.0 / (1.0 + mu), mu / (1.0 + mu), 0.0), init=prev, tol=tol, max_iter=max_iter)

    w_prev, mu_hi = res_d["weights"], 1.0
    res_hi = _solve(mu_hi, w_prev)
    w_prev = res_hi["weights"]
    if float(res_hi["objectives"][1].item()) >= h:
        best, mu_lo = (mu_hi, res_hi), 0.5
        for _ in range(60):
            res_lo = _solve(mu_lo, w_prev)
            w_prev = res_lo["weights"]
            if float(res_lo["objectives"][1].item()) < h:
                break
            best, mu_hi, mu_lo = (mu_lo, res_lo), mu_lo, mu_lo * 0.5
    else:
        mu_lo, best = mu_hi, (mu_hi, res_a)
        for _ in range(60):
            mu_hi *= 2.0
            res_hi = _solve(mu_hi, w_prev)
            w_prev = res_hi["weights"]
            if float(res_hi["objectives"][1].item()) >= h:
                best = (mu_hi, res_hi)
                break
            mu_lo = mu_hi

    log_lo, log_hi = _log(mu_lo), _log(mu_hi)
    for _ in range(bisection):
        mu_mid = _exp(0.5 * (log_lo + log_hi))
        res_mid = _solve(mu_mid, w_prev)
        w_prev = res_mid["weights"]
        if float(res_mid["objectives"][1].item()) >= h:
            best, log_hi = (mu_mid, res_mid), _log(mu_mid)
        else:
            log_lo = _log(mu_mid)

    mu_star, res_star = best
    ell_a = float(res_star["objectives"][1].item())
    gap = max(0.0, mu_star * (ell_a - h) + (1.0 + mu_star) * res_star["gap"])
    return {"weights": res_star["weights"], "information": res_star["information"], "objectives": res_star["objectives"],
            "mu": float(mu_star), "efficiency_A": _exp(ell_a - r_a), "gap": gap}
