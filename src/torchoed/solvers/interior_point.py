"""Primal-dual interior-point search for finite-scenario D-maximin designs (§161 certificate)."""
import torch

from ..certificates.robust import _maximin_evaluate
from ..information import weighted_information


def _max_step(x: torch.Tensor, dx: torch.Tensor) -> float:
    neg = dx < 0
    return float((-x[neg] / dx[neg]).min().item()) if bool(neg.any()) else float("inf")


def _maximin_interior(
    F: torch.Tensor,
    local: torch.Tensor,
    bounds: torch.Tensor,
    tol: float,
    max_iter: int,
) -> dict[str, torch.Tensor | float | int | str]:
    """Mehrotra predictor-corrector search for maximin D-efficiency; certified by §161."""
    K, m, p = F.shape
    cap = min(max_iter, 200)
    iu = torch.triu_indices(p, p, device=F.device)
    c = torch.where(iu[0] == iu[1], 1.0, 2.0 ** 0.5).to(dtype=F.dtype)
    w, lam = F.new_full((m,), 1.0 / m), F.new_full((K,), 1.0 / K)
    L0, info0 = torch.linalg.cholesky_ex(weighted_information(F, w.expand(K, -1)))
    if bool((info0 != 0).any()):
        cert = _maximin_evaluate(F, w, "D", None, lam, local, bounds)[1]
        return dict(weights=w.clone(), lam=lam.clone(), worst_efficiency_lower=cert["worst_efficiency_lower"],
                    ratio_bound=cert["ratio_bound"], iterations=0, temperature=0.0, reason="numerical")
    v0 = (2.0 * L0.diagonal(dim1=-2, dim2=-1).log().sum(-1) - local) / p
    t, z, nu = v0.min() - 0.1, torch.ones_like(w), F.new_tensor(1.0)
    s, best = v0 - t, None

    for it in range(cap + 1):
        L, info = torch.linalg.cholesky_ex(weighted_information(F, w.expand(K, -1)))
        if bool((info != 0).any()):
            return {**best, "iterations": it, "reason": "numerical"}  # type: ignore[dict-item]
        v = (2.0 * L.diagonal(dim1=-2, dim2=-1).log().sum(-1) - local) / p
        Z = torch.linalg.solve_triangular(L, F.transpose(-1, -2), upper=False)
        g = Z.square().sum(1) / p
        wn, ln = w.clamp(min=0.0), lam.clamp(min=0.0)
        wn, ln = wn / wn.sum(), ln / ln.sum()
        cert = _maximin_evaluate(F, wn, "D", None, ln, local, bounds)[1]
        if best is None or cert["ratio_bound"] > best["ratio_bound"]:
            best = dict(weights=wn.clone(), lam=ln.clone(), worst_efficiency_lower=cert["worst_efficiency_lower"],
                        ratio_bound=cert["ratio_bound"], iterations=it, temperature=0.0, reason="max_iter")
        if cert["ratio_bound"] >= 1.0 - tol or it == cap:
            return {**best, "iterations": it, "reason": "certified" if cert["ratio_bound"] >= 1.0 - tol else "max_iter"}
        mu = (lam @ s + w @ z) / (K + m)
        V = Z[:, iu[0]] * Z[:, iu[1]] * c[None, :, None]
        B = (V * (lam / p).sqrt()[:, None, None]).reshape(-1, m)
        D1, rp, rd = lam / s, v - t - s, -(lam @ g) - z + nu
        A = F.new_zeros((m + 2, m + 2))
        A[:m, :m] = B.mT @ B + (g * D1[:, None]).mT @ g
        A[:m, :m].diagonal().add_(z / w)
        A[:m, m] = A[m, :m] = -(D1 @ g)
        A[m, m] = D1.sum()
        A[:m, m + 1] = A[m + 1, :m] = 1.0
        sc = torch.cat([w.sqrt(), F.new_ones(2)])
        LU, pivots, lu_info = torch.linalg.lu_factor_ex(A * sc[:, None] * sc[None, :])
        if int(lu_info.item()) != 0 or not bool(torch.isfinite(LU).all()):
            return {**best, "iterations": it, "reason": "numerical"}

        def step(mu_, cs, cw):
            a, b = (mu_ - lam * s - cs - lam * rp) / s, (mu_ - w * z - cw) / w
            rhs = torch.cat([-rd + a @ g + b, (1.0 - lam.sum() - a.sum()).unsqueeze(0), (1.0 - w.sum()).unsqueeze(0)])
            x = sc * torch.linalg.lu_solve(LU, pivots, (sc * rhs).unsqueeze(-1)).squeeze(-1)
            dw, dt, dnu = x[:m], x[m], x[m + 1]
            ds = g @ dw - dt + rp
            return dw, dt, dnu, ds, a + lam * rp / s - lam * ds / s, b - z * dw / w

        dw, dt, dnu, ds, dlam, dz = step(0.0, 0.0, 0.0)
        if not all(bool(torch.isfinite(u).all()) for u in (dw, dt, dnu, ds, dlam, dz)):
            return {**best, "iterations": it, "reason": "numerical"}
        ap, ad = min(1.0, _max_step(w, dw), _max_step(s, ds)), min(1.0, _max_step(lam, dlam), _max_step(z, dz))
        sigma = (((lam + ad * dlam) @ (s + ap * ds) + (w + ap * dw) @ (z + ad * dz)) / (K + m) / mu) ** 3
        dw, dt, dnu, ds, dlam, dz = step(sigma * mu, dlam * ds, dw * dz)
        if not all(bool(torch.isfinite(u).all()) for u in (dw, dt, dnu, ds, dlam, dz)):
            return {**best, "iterations": it, "reason": "numerical"}
        ap = min(1.0, 0.99 * min(_max_step(w, dw), _max_step(s, ds)))
        ad = min(1.0, 0.99 * min(_max_step(lam, dlam), _max_step(z, dz)))
        w, s, t = w + ap * dw, s + ap * ds, t + ap * dt
        w = w / w.sum()  # rounding drift; weighted_information accepts 64 eps
        lam, z, nu = lam + ad * dlam, z + ad * dz, nu + ad * dnu
    assert best is not None
    return best
