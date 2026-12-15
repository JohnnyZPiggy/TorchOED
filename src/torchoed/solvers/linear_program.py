"""Mehrotra predictor-corrector LP solver with a simplex-row block for small internal subproblems."""
from collections.abc import Callable

import torch


def _max_step(v: torch.Tensor, dv: torch.Tensor) -> float:
    neg = dv < 0
    return float((-v[neg] / dv[neg]).min().item()) if bool(neg.any()) else float("inf")


def _solve_lp(
    c: torch.Tensor,
    G: torch.Tensor,
    b: torch.Tensor,
    rows: int,
    width: int,
    *,
    tol: float = 1e-11,
    max_iter: int = 60,
    check: Callable[[torch.Tensor, torch.Tensor], bool] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Solve min c @ x, x >= 0, with sum(x[i*width:(i+1)*width]) = b[i] for i < rows and G @ x = b[rows:].

    `check(x, y)` sees each iterate with mu <= 1e-5; the search stops when it returns True and mu <= 1e-9.
    Returns (x, y, iterations). The simplex rows are eliminated, so only a len(G) x len(G) system is factorized.
    """
    n, nz = c.numel(), rows * width
    x, s, y = torch.ones_like(c), torch.ones_like(c), torch.zeros_like(b)
    bnorm, cnorm = 1.0 + float(b.abs().max().item()), 1.0 + float(c.abs().max().item())

    def mul(v: torch.Tensor) -> torch.Tensor:
        return torch.cat([v[:nz].reshape(rows, width).sum(1), G @ v])

    def mul_t(u: torch.Tensor) -> torch.Tensor:
        out = G.T @ u[rows:]
        out[:nz] += u[:rows].repeat_interleave(width)
        return out

    for it in range(max_iter):
        rb, rc, mu = b - mul(x), c - mul_t(y) - s, float((x @ s).item()) / n
        if (mu <= tol and float(rb.abs().max().item()) / bnorm <= tol
                and float(rc.abs().max().item()) / cnorm <= tol):
            return x, y, it
        if check is not None and mu <= 1e-5 and check(x, y) and mu <= 1e-9:
            return x, y, it
        d = x / s
        Gd = G * d
        D, C = d[:nz].reshape(rows, width).sum(1), Gd[:, :nz].reshape(len(G), rows, width).sum(2)
        H = Gd @ G.T
        q = H.diagonal().clamp_min(1e-300).rsqrt()
        M = (H - (C / D) @ C.T) * q[:, None] * q
        for ridge in (1e-16, 1e-14, 1e-12, 1e-10):
            M.diagonal().add_(ridge)
            L, info = torch.linalg.cholesky_ex(M)
            if int(info.item()) == 0:
                break
        else:
            return x, y, it

        def solve(rxs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            rhs = rb - mul(rxs / s - d * rc)
            u = q * torch.cholesky_solve((q * (rhs[rows:] - C @ (rhs[:rows] / D))).unsqueeze(-1), L).squeeze(-1)
            dy = torch.cat([(rhs[:rows] - C.T @ u) / D, u])
            ds = rc - mul_t(dy)
            return (rxs - x * ds) / s, dy, ds

        dx, dy, ds = solve(-x * s)
        if not all(bool(torch.isfinite(u).all()) for u in (dx, dy, ds)):
            return x, y, it
        ap, ad = min(1.0, _max_step(x, dx)), min(1.0, _max_step(s, ds))
        mu_aff = float(((x + ap * dx) @ (s + ad * ds)).item()) / n
        sigma = min(1.0, max(0.0, mu_aff / max(mu, 1e-300))) ** 3
        dx, dy, ds = solve(-x * s + sigma * mu - dx * ds)
        if not all(bool(torch.isfinite(u).all()) for u in (dx, dy, ds)):
            return x, y, it
        ap, ad = min(1.0, 0.995 * _max_step(x, dx)), min(1.0, 0.995 * _max_step(s, ds))
        x, y, s = x + ap * dx, y + ad * dy, s + ad * ds
    return x, y, max_iter
