"""Relaxed D-optimal sensor placement via small-side log-det (§198 (a))."""
import torch


def _finite(x: float) -> bool:
    return x == x and abs(x) != float("inf")


def _psi_grad_z(K: torch.Tensor, w: torch.Tensor, inv_s2: float) -> tuple[float, torch.Tensor, torch.Tensor]:
    s = w.clamp_min(0.0).sqrt()
    m = K.shape[0]
    A = torch.eye(m, dtype=K.dtype, device=K.device) + inv_s2 * (s.unsqueeze(1) * K * s.unsqueeze(0))
    L = torch.linalg.cholesky(A)
    psi = float(2.0 * torch.diagonal(L).log().sum())
    Z = torch.linalg.solve_triangular(L, s.unsqueeze(1) * K, upper=False)
    grad = inv_s2 * (torch.diagonal(K) - inv_s2 * Z.square().sum(dim=0))
    return psi, grad, Z


def _psi_and_grad(K: torch.Tensor, w: torch.Tensor, inv_s2: float) -> tuple[float, torch.Tensor]:
    psi, grad, _ = _psi_grad_z(K, w, inv_s2)
    return psi, grad


def sensor_placement(K: torch.Tensor, k: int, *, sigma: float = 1.0, tol: float = 1e-8,
                     max_iter: int = 10_000) -> dict[str, torch.Tensor | float | int | str]:
    """Relaxed D-optimal sensor placement via pairwise (mass-transfer) steps with the Frank–Wolfe gap certificate (§198 (a)).

    Maximizes Psi(w) = log det(I_m + sigma^{-2} D_w^{1/2} K D_w^{1/2}) = 2 * EIG (nats) over
    {w in [0, 1]^m : sum(w) = k}. Returns float64/float32 bounds (not interval certificates)
    satisfying Psi* <= value + gap for the m << n small-side form only.
    """
    if (not isinstance(K, torch.Tensor) or K.ndim != 2 or K.shape[0] != K.shape[1] or K.shape[0] < 1
            or K.dtype not in (torch.float32, torch.float64) or not bool(torch.isfinite(K).all())):
        raise ValueError("K must be a finite square float32/float64 matrix")
    m = K.shape[0]
    if type(k) is not int or k < 1 or k > m:
        raise ValueError("k must be an int in [1, m]")
    if (isinstance(sigma, bool) or not isinstance(sigma, (int, float)) or not _finite(float(sigma)) or sigma <= 0.0
            or isinstance(tol, bool) or not isinstance(tol, (int, float)) or not _finite(float(tol)) or tol < 0.0
            or type(max_iter) is not int or max_iter < 1):
        raise ValueError("require finite sigma > 0, tol >= 0, and int max_iter >= 1")
    inv_s2 = 1.0 / (float(sigma) * float(sigma))
    w = K.new_full((m,), float(k) / m)
    neg_inf, pos_inf = K.new_full((), float("-inf")), K.new_full((), float("inf"))
    for it in range(max_iter):
        psi, g, Z = _psi_grad_z(K, w, inv_s2)
        gap = float(g.topk(k).values.sum() - (g * w).sum())
        if gap <= tol:
            return {"weights": w, "value": psi, "gap": gap, "iterations": it, "reason": "certified"}
        i = int(torch.where(w < 1.0, g, neg_inf).argmax())
        j = int(torch.where(w > 0.0, g, pos_inf).argmin())
        wi, wj = float(w[i]), float(w[j])
        t_max = min(1.0 - wi, wj)
        qii, qjj = float(g[i]), float(g[j])
        qij = inv_s2 * (float(K[i, j]) - inv_s2 * float((Z[:, i] * Z[:, j]).sum()))
        a, b = qii - qjj, qii * qjj - qij * qij
        if a - 2.0 * b * t_max >= 0.0:
            w[i] = 1.0 if 1.0 - wi <= wj else min(1.0, wi + t_max)
            w[j] = 0.0 if wj <= 1.0 - wi else max(0.0, wj - t_max)
        else:
            t = a / (2.0 * b)
            w[i], w[j] = wi + t, wj - t
    psi, g = _psi_and_grad(K, w, inv_s2)
    gap = float(g.topk(k).values.sum() - (g * w).sum())
    return {"weights": w, "value": psi, "gap": gap, "iterations": max_iter,
            "reason": "certified" if gap <= tol else "max_iter"}
