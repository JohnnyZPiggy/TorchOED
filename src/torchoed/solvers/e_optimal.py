"""E-optimal approximate design solvers (§177, §183)."""
import torch

from ..operators.projections import _entropic_prox, _project_simplex, _project_spectraplex


def e_optimal_design(
    F: torch.Tensor, *, tol: float = 1e-4, max_iter: int = 100_000, method: str = "extragradient"
) -> dict[str, torch.Tensor | float | int]:
    """E-optimal approximate design by §177 fixed-step, §183(a) adaptive, or §183(b) entropic mirror-prox.

    Returns L = value <= V <= upper = U (V the E-optimal lambda_min); efficiency_bound = L / U
    lower-bounds lambda_min(M(w_bar)) / V when V > 0. Ergodic rate U - L <= 2 L_bd / T (fixed),
    4 L_bd / T (adaptive), or 2 R (log N + log p) / T (entropic). Float64 bounds, not interval certificates.
    """
    if (not isinstance(F, torch.Tensor) or F.dtype != torch.float64 or F.ndim != 2
            or F.shape[1] < 1 or F.shape[0] < F.shape[1] or not bool(torch.isfinite(F).all())
            or not (0.0 <= tol < 1.0) or type(max_iter) is not int or max_iter < 1
            or method not in ("extragradient", "adaptive", "entropic")):
        raise ValueError(
            "F must be finite float64 (N, p) with N >= p >= 1, 0 <= tol < 1, "
            "int max_iter >= 1, method in ('extragradient', 'adaptive', 'entropic')"
        )
    N, p = F.shape
    w = F.new_full((N,), 1.0 / N)
    E = torch.eye(p, dtype=F.dtype, device=F.device) / p
    L_bd = float(F.square().sum(dim=1).square().sum().sqrt())
    if L_bd == 0.0:
        return dict(weights=w, value=0.0, upper=0.0, efficiency_bound=1.0, E=E, iterations=0)
    eta = 1.0 / L_bd
    w_sum = torch.zeros_like(w)
    E_sum = torch.zeros_like(E)
    w_bar, E_bar, L, U, T = w, E, 0.0, 0.0, 0
    if method == "extragradient":
        for T in range(1, max_iter + 1):
            wy = _project_simplex(w + eta * ((F @ E) * F).sum(dim=1))
            Ey = _project_spectraplex(E - eta * ((F * w[:, None]).T @ F))
            w = _project_simplex(w + eta * ((F @ Ey) * F).sum(dim=1))
            E = _project_spectraplex(E - eta * ((F * wy[:, None]).T @ F))
            w_sum += wy
            E_sum += Ey
            w_bar = w_sum / T
            E_bar = E_sum / T
            M_bar = (F * w_bar[:, None]).T @ F
            L = float(torch.linalg.eigvalsh(M_bar)[0])
            U = float(((F @ E_bar) * F).sum(dim=1).max())
            if U > 0.0 and L >= (1.0 - tol) * U:
                break
    elif method == "adaptive":
        eta_sum = 0.0
        for T in range(1, max_iter + 1):
            gw = ((F @ E) * F).sum(dim=1)
            Mw = (F * w[:, None]).T @ F
            if T > 1:
                eta *= 2.0
            while True:
                wy = _project_simplex(w + eta * gw)
                Ey = _project_spectraplex(E - eta * Mw)
                gwy = ((F @ Ey) * F).sum(dim=1)
                Mwy = (F * wy[:, None]).T @ F
                dF = float(((gwy - gw).square().sum() + (Mwy - Mw).square().sum()).sqrt())
                dy = float(((wy - w).square().sum() + (Ey - E).square().sum()).sqrt())
                if eta * dF <= dy + 1e-13 * eta:
                    break
                eta *= 0.5
            w = _project_simplex(w + eta * gwy)
            E = _project_spectraplex(E - eta * Mwy)
            w_sum += eta * wy
            E_sum += eta * Ey
            eta_sum += eta
            w_bar = w_sum / eta_sum
            E_bar = E_sum / eta_sum
            M_bar = (F * w_bar[:, None]).T @ F
            L = float(torch.linalg.eigvalsh(M_bar)[0])
            U = float(((F @ E_bar) * F).sum(dim=1).max())
            if U > 0.0 and L >= (1.0 - tol) * U:
                break
    else:
        u = torch.zeros(N, dtype=F.dtype, device=F.device)
        G = torch.zeros((p, p), dtype=F.dtype, device=F.device)
        eta, eta_sum = 1.0 / float(F.square().sum(dim=1).max()), 0.0
        for T in range(1, max_iter + 1):
            gw = ((F @ E) * F).sum(dim=1)
            Mw = (F * w[:, None]).T @ F
            if T > 1:
                eta *= 2.0
            while True:
                _, _, wy, Ey = _entropic_prox(u, G, eta, gw, Mw)
                gwy = ((F @ Ey) * F).sum(dim=1)
                Mwy = (F * wy[:, None]).T @ F
                da = float((gwy - gw).abs().max())
                dB = float(torch.linalg.eigvalsh(0.5 * ((Mwy - Mw) + (Mwy - Mw).T)).abs().max())
                dw = float((wy - w).abs().sum())
                dE = float(torch.linalg.eigvalsh(0.5 * ((Ey - E) + (Ey - E).T)).abs().sum())
                if eta * (da * da + dB * dB) ** 0.5 <= (dw * dw + dE * dE) ** 0.5 + 1e-13 * eta:
                    break
                eta *= 0.5
            u, G, w, E = _entropic_prox(u, G, eta, gwy, Mwy)
            w_sum += eta * wy
            E_sum += eta * Ey
            eta_sum += eta
            w_bar = w_sum / eta_sum
            E_bar = E_sum / eta_sum
            M_bar = (F * w_bar[:, None]).T @ F
            L = float(torch.linalg.eigvalsh(M_bar)[0])
            U = float(((F @ E_bar) * F).sum(dim=1).max())
            if U > 0.0 and L >= (1.0 - tol) * U:
                break
    return dict(weights=w_bar, value=L, upper=U, efficiency_bound=L / U if U > 0.0 else 0.0, E=E_bar, iterations=T)
