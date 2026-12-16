"""Shared primal-dual interior-point search for finite-scenario concave maximin problems."""
from collections.abc import Callable

import torch


def _max_step(x: torch.Tensor, dx: torch.Tensor) -> float:
    neg = dx < 0
    return float((-x[neg] / dx[neg]).min().item()) if bool(neg.any()) else float("inf")


def _interior_maximin(
    K: int,
    m: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
    oracle: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None],
    evaluate: Callable[[torch.Tensor, torch.Tensor, int], tuple[float, bool, object]],
    max_iter: int,
) -> tuple[object, int, str]:
    """Mehrotra predictor-corrector search for max_{w in Delta_m} min_k phi_k(w) with concave phi_k."""
    cap = min(max_iter, 200)
    w = torch.full((m,), 1.0 / m, dtype=dtype, device=device)
    lam = torch.full((K,), 1.0 / K, dtype=dtype, device=device)
    init = oracle(w, lam)
    if init is None:
        return evaluate(w, lam, 0)[2], 0, "numerical"
    v0 = init[0]
    t, z, nu = v0.min() - 0.1, torch.ones_like(w), w.new_tensor(1.0)
    s, best, best_score = v0 - t, None, -float("inf")

    for it in range(cap + 1):
        out = oracle(w, lam)
        if out is None:
            return best, it, "numerical"
        v, g, H = out
        wn, ln = w.clamp(min=0.0), lam.clamp(min=0.0)
        wn, ln = wn / wn.sum(), ln / ln.sum()
        score, done, payload = evaluate(wn, ln, it)
        if best is None or score > best_score:
            best, best_score = payload, score
        if done or it == cap:
            return best, it, "certified" if done else "max_iter"
        mu = (lam @ s + w @ z) / (K + m)
        D1, rp, rd = lam / s, v - t - s, -(lam @ g) - z + nu
        A = w.new_zeros((m + 2, m + 2))
        A[:m, :m] = H + (g * D1[:, None]).mT @ g
        A[:m, :m].diagonal().add_(z / w)
        A[:m, m] = A[m, :m] = -(D1 @ g)
        A[m, m] = D1.sum()
        A[:m, m + 1] = A[m + 1, :m] = 1.0
        sc = torch.cat([w.sqrt(), w.new_ones(2)])
        LU, pivots, lu_info = torch.linalg.lu_factor_ex(A * sc[:, None] * sc[None, :])
        if int(lu_info.item()) != 0 or not bool(torch.isfinite(LU).all()):
            return best, it, "numerical"

        def step(mu_, cs, cw):
            a, b = (mu_ - lam * s - cs - lam * rp) / s, (mu_ - w * z - cw) / w
            rhs = torch.cat([-rd + a @ g + b, (1.0 - lam.sum() - a.sum()).unsqueeze(0), (1.0 - w.sum()).unsqueeze(0)])
            x = sc * torch.linalg.lu_solve(LU, pivots, (sc * rhs).unsqueeze(-1)).squeeze(-1)
            dw, dt, dnu = x[:m], x[m], x[m + 1]
            ds = g @ dw - dt + rp
            return dw, dt, dnu, ds, a + lam * rp / s - lam * ds / s, b - z * dw / w

        dw, dt, dnu, ds, dlam, dz = step(0.0, 0.0, 0.0)
        if not all(bool(torch.isfinite(u).all()) for u in (dw, dt, dnu, ds, dlam, dz)):
            return best, it, "numerical"
        ap, ad = min(1.0, _max_step(w, dw), _max_step(s, ds)), min(1.0, _max_step(lam, dlam), _max_step(z, dz))
        sigma = (((lam + ad * dlam) @ (s + ap * ds) + (w + ap * dw) @ (z + ad * dz)) / (K + m) / mu) ** 3
        dw, dt, dnu, ds, dlam, dz = step(sigma * mu, dlam * ds, dw * dz)
        if not all(bool(torch.isfinite(u).all()) for u in (dw, dt, dnu, ds, dlam, dz)):
            return best, it, "numerical"
        ap = min(1.0, 0.99 * min(_max_step(w, dw), _max_step(s, ds)))
        ad = min(1.0, 0.99 * min(_max_step(lam, dlam), _max_step(z, dz)))
        w, s, t = w + ap * dw, s + ap * ds, t + ap * dt
        w = w / w.sum()  # rounding drift; weighted_information accepts 64 eps
        lam, z, nu = lam + ad * dlam, z + ad * dz, nu + ad * dnu
    return best, cap, "max_iter"


def _maximin_active_set(
    F: torch.Tensor, criterion: str, B: torch.Tensor | None, local: torch.Tensor,
    bounds: torch.Tensor, init_support: torch.Tensor, solve_sub: Callable[[torch.Tensor, float], dict],
    tol: float, *, n0: int = 200, add: int = 200, rounds: int = 40,
) -> dict[str, torch.Tensor | float | int | str]:
    """Active-set wrapper around _maximin_interior for m > 2 000 with full-set §161–§162 certificates."""
    K, m, p = F.shape
    dev = F.device
    S = torch.cat((torch.linspace(0, m - 1, min(n0, m), device=dev).round().long(),
                   init_support.to(device=dev, dtype=torch.long))).unique()
    gen = torch.Generator().manual_seed(0)
    while len(S) < m:
        u = F.new_full((len(S),), 1.0 / len(S))
        if not bool((torch.linalg.cholesky_ex(torch.einsum("kmi,m,kmj->kij", F[:, S], u, F[:, S])).info != 0).any()):
            break
        S = torch.cat((S, torch.randint(0, m, (min(n0, m),), generator=gen).to(device=dev))).unique()
    best, total_iters = None, 0
    for _ in range(rounds):
        sol = solve_sub(F[:, S], tol * 0.3)
        total_iters += int(sol["iterations"])
        ws, lam = sol["weights"], sol["lam"]
        w = torch.zeros(m, dtype=F.dtype, device=dev)
        w[S] = ws
        L = torch.linalg.cholesky(torch.einsum("kmi,m,kmj->kij", F[:, S], ws, F[:, S]))
        h = torch.zeros(m, dtype=F.dtype, device=dev)
        if criterion == "D":
            values = 2.0 * L.diagonal(dim1=-2, dim2=-1).log().sum(-1)
            for k in range(K):
                h.add_(torch.linalg.solve_triangular(L[k], F[k].T, upper=False).square().sum(0), alpha=float(lam[k] / p))
            low = ((values - local + p * bounds.log()) / p).min()
            high = (lam * (values - local) / p).sum() + h.max().log()
            worst, rb, thresh = float(low.exp()), float((low - high).exp()), 1.0
        else:
            values = F.new_empty((K,))
            for k in range(K):
                inv = torch.cholesky_inverse(L[k])
                values[k] = inv.diagonal().sum() if criterion == "A" else (B[k] * inv).sum()
                Rk = F[k] @ inv
                h.add_(Rk.square().sum(1) if criterion == "A" else (Rk * (Rk @ B[k])).sum(1), alpha=float(lam[k] / local[k]))
            T, cost = (values / (bounds * local)).max(), (lam * values / local).sum()
            worst, rb, thresh = float(1.0 / T), float(cost.square() / h.max() / T), float(cost)
        cand = dict(weights=w, lam=lam.clone(), worst_efficiency_lower=worst,
                    ratio_bound=rb, iterations=total_iters, temperature=0.0, reason="max_iter")
        if best is None or rb > float(best["ratio_bound"]):
            best = cand
        if rb >= 1.0 - tol:
            return {**cand, "reason": "certified"}
        keep = S[ws > 1e-9]
        pk = torch.nonzero((h[1:-1] >= h[:-2]) & (h[1:-1] >= h[2:]) & (h[1:-1] > thresh)).flatten() + 1
        pk_top = pk[h[pk].argsort(descending=True)[:add]]
        v = h.topk(min(add * 5, m)).indices
        add_idx = torch.cat((pk_top, v[h[v] > thresh]))[:add] if len(pk_top) < add else pk_top
        S_new = torch.cat((keep, add_idx)).unique()
        if len(S_new) == len(S) and bool((S_new == S).all()):
            break
        S = S_new
    return {**best, "iterations": total_iters, "reason": "max_iter"}
