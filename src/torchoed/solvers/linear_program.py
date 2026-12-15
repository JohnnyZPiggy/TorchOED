"""Dense Mehrotra predictor-corrector LP solver for small internal subproblems."""
import torch


def _max_step(v: torch.Tensor, dv: torch.Tensor) -> float:
    neg = dv < 0
    return float((-v[neg] / dv[neg]).min().item()) if bool(neg.any()) else float("inf")


def _solve_lp(
    c: torch.Tensor,
    A: torch.Tensor,
    b: torch.Tensor,
    *,
    tol: float = 1e-11,
    max_iter: int = 60,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Solve min c @ x s.t. A @ x = b, x >= 0; returns (x, y, iterations)."""
    m, n = A.shape
    x = torch.ones(n, dtype=c.dtype, device=c.device)
    s = torch.ones(n, dtype=c.dtype, device=c.device)
    y = torch.zeros(m, dtype=c.dtype, device=c.device)
    bnorm = 1.0 + float(b.abs().max().item())
    cnorm = 1.0 + float(c.abs().max().item())

    for it in range(max_iter):
        rb = b - A @ x
        rc = c - A.T @ y - s
        mu = float((x @ s).item()) / n
        if (mu <= tol and float(rb.abs().max().item()) / bnorm <= tol
                and float(rc.abs().max().item()) / cnorm <= tol):
            return x, y, it
        d = x / s
        M = (A * d[None, :]) @ A.T
        M.diagonal().add_(1e-14 * M.diagonal().max().clamp_min(1e-30))
        L, info = torch.linalg.cholesky_ex(M)
        if int(info.item()) != 0 or not bool(torch.isfinite(L).all()):
            return x, y, it

        def solve(rxs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            rhs = rb - A @ (rxs / s - d * rc)
            dy = torch.cholesky_solve(rhs.unsqueeze(-1), L).squeeze(-1)
            ds = rc - A.T @ dy
            dx = (rxs - x * ds) / s
            return dx, dy, ds

        dx_a, dy_a, ds_a = solve(-x * s)
        if not all(bool(torch.isfinite(u).all()) for u in (dx_a, dy_a, ds_a)):
            return x, y, it
        ap = min(1.0, _max_step(x, dx_a))
        ad = min(1.0, _max_step(s, ds_a))
        mu_aff = float(((x + ap * dx_a) @ (s + ad * ds_a)).item()) / n
        sigma = min(1.0, max(0.0, mu_aff / max(mu, 1e-300))) ** 3
        dx, dy, ds = solve(-x * s + sigma * mu - dx_a * ds_a)
        if not all(bool(torch.isfinite(u).all()) for u in (dx, dy, ds)):
            return x, y, it
        ap = min(1.0, 0.995 * _max_step(x, dx))
        ad = min(1.0, 0.995 * _max_step(s, ds))
        x, y, s = x + ap * dx, y + ad * dy, s + ad * ds
    return x, y, max_iter
