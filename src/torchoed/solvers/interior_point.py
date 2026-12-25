"""Shared primal-dual interior-point search for finite-scenario concave maximin problems."""
from collections.abc import Callable

import torch


from ..certificates.robust import (
    _certified_b_metric,
    _maximin_evaluate,
    _maximin_lazy_upper,
    _maximin_ratio_certified_a,
    _maximin_ratio_certified_d,
    _maximin_ratio_certified_i,
    _maximin_screen,
    _maximin_screen_a,
    _maximin_screen_i,
    _maximin_screen_lev,
    _score_envelope,
)
from ..operators.information import weighted_information

_LAZY_MIN_M = 10_000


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
    w0: torch.Tensor | None = None,
    lam0: torch.Tensor | None = None,
) -> tuple[object, int, str]:
    """Mehrotra predictor-corrector search for max_{w in Delta_m} min_k phi_k(w) with concave phi_k."""
    cap = min(max_iter, 200)
    if w0 is None:
        w = torch.full((m,), 1.0 / m, dtype=dtype, device=device)
    else:
        w = 0.5 * w0.to(dtype=dtype, device=device) + 0.5 / m
        w = w / w.sum()
    if lam0 is None:
        lam = torch.full((K,), 1.0 / K, dtype=dtype, device=device)
    else:
        lam = 0.5 * lam0.to(dtype=dtype, device=device) + 0.5 / K
        lam = lam / lam.sum()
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
    bounds: torch.Tensor, init_support: torch.Tensor, solve_sub: Callable[..., dict],
    tol: float, *, n0: int = 200, add: int = 200, rounds: int = 40, scan: str = "float64",
    screen: bool = False,
) -> dict[str, torch.Tensor | float | int | str]:
    """Active-set wrapper around _maximin_interior for m > 2 000 with full-set §161–§162 certificates."""
    _, m, p = F.shape
    dev = F.device
    S = torch.cat((torch.linspace(0, m - 1, min(n0, m), device=dev).round().long(),
                   init_support.to(device=dev, dtype=torch.long))).unique()
    gen = torch.Generator().manual_seed(0)
    while len(S) < m:
        u = F.new_full((len(S),), 1.0 / len(S))
        if not bool((torch.linalg.cholesky_ex(torch.einsum("kmi,m,kmj->kij", F[:, S], u, F[:, S])).info != 0).any()):
            break
        S = torch.cat((S, torch.randint(0, m, (min(n0, m),), generator=gen).to(device=dev))).unique()
    alive = torch.ones(m, dtype=torch.bool, device=dev) if screen else None
    idx = torch.arange(m, device=dev) if screen else None
    use_lazy = screen and m >= _LAZY_MIN_M and scan == "float64" and criterion in ("D", "A", "I")
    metrics = (
        [_certified_b_metric(B[k]) for k in range(B.shape[0])]
        if use_lazy and criterion == "I" and B is not None
        else None
    )
    s_anc = Dm_anc = M_anc = H_anc = l_anc = lam_anc = None
    lazy_evals: list[int] = []
    best, total_iters = None, 0
    w_prev = lam_prev = None
    for _ in range(rounds):
        if w_prev is None:
            sol = solve_sub(F[:, S], tol * 0.3)
        else:
            ws0 = w_prev[S]
            ws0_sum = float(ws0.sum())
            w0 = ws0 / ws0_sum if ws0_sum > 0.0 else F.new_full((len(S),), 1.0 / len(S))
            sol = solve_sub(F[:, S], tol * 0.3, w0, lam_prev)
        total_iters += int(sol["iterations"])
        ws, lam = sol["weights"], sol["lam"]
        w = torch.zeros(m, dtype=F.dtype, device=dev)
        w[S] = ws
        w_prev, lam_prev = w, lam
        if screen:
            did_lazy = False
            if use_lazy and s_anc is not None:
                N = torch.stack([
                    weighted_information(F[k, S], ws, max_elements=max(1_000_000, F[k, S].numel()))
                    for k in range(F.shape[0])
                ])
                idx0 = S[alive[S]]
                sens0, cert0 = _maximin_evaluate(
                    F[:, idx0], w[idx0], criterion, B, lam, local, bounds,
                    scan=scan, infos=N, return_infos=True,
                )
                _, h_envs = _score_envelope(N, cert0["inverses"], criterion, metrics=metrics)
                u = _maximin_lazy_upper(
                    s_anc, Dm_anc, lam_anc, lam, M_anc, N, criterion,
                    l_anc, float(h_envs.max()), B=B, metrics=metrics,
                )
                if u is not None:
                    x0 = sens0 if criterion == "D" else sens0 / local[:, None]
                    L = (lam[:, None] * x0).sum(0).max()
                    thresh0 = 1.0 if criterion == "D" else float((lam * cert0["scenario_values"] / local).sum())
                    tau = torch.minimum(L, L.new_tensor(thresh0 * p if criterion == "D" else thresh0))
                    idx1 = torch.cat((idx0, idx[u >= tau])).unique()
                    if idx1.numel() <= int(idx.numel()) // 2:
                        sens_eval, cert = _maximin_evaluate(
                            F[:, idx1], w[idx1], criterion, B, lam, local, bounds, scan=scan, infos=N,
                        )
                        eval_idx = idx1
                        h = torch.full((m,), float("-inf"), dtype=F.dtype, device=dev)
                        h[idx1] = (lam[:, None] * sens_eval / (p if criterion == "D" else local[:, None])).sum(0)
                        did_lazy = True
            if not did_lazy:
                all_alive = bool(alive.all())
                sens_eval, cert = _maximin_evaluate(
                    F if all_alive else F[:, idx], w if all_alive else w[idx],
                    criterion, B, lam, local, bounds, scan=scan, return_infos=use_lazy,
                )
                eval_idx = idx
                x_eval = sens_eval if criterion == "D" else sens_eval / local[:, None]
                score_eval = (lam[:, None] * x_eval).sum(0)
                h = torch.full((m,), float("-inf"), dtype=F.dtype, device=dev)
                h[idx] = score_eval / p if criterion == "D" else score_eval
                if use_lazy:
                    s_anc = score_eval
                    Dm_anc = x_eval.amax(0)
                    M_anc = cert["infos"]
                    H_anc = cert["inverses"]
                    l_anc = float(_score_envelope(M_anc, H_anc, criterion, metrics=metrics)[0].min())
                    lam_anc = lam.clone()
            lazy_evals.append(int(eval_idx.numel()))
        else:
            sens, cert = _maximin_evaluate(F, w, criterion, B, lam, local, bounds, scan=scan)
            h = (lam[:, None] * sens / (p if criterion == "D" else local[:, None])).sum(0)
        thresh = 1.0 if criterion == "D" else float((lam * cert["scenario_values"] / local).sum())
        rb = cert["ratio_bound"]
        cand = dict(weights=w, lam=lam.clone(), worst_efficiency_lower=cert["worst_efficiency_lower"],
                    ratio_bound=rb, iterations=total_iters, temperature=0.0, reason="max_iter")
        if screen:
            cand["screened"] = int((~alive).sum().item())
            cand["lazy_evaluated"] = lazy_evals[-1]
            cand["_lazy_evals"] = list(lazy_evals)
        if best is None or rb > float(best["ratio_bound"]):
            best = cand
        if rb >= 1.0 - tol:
            out = {**cand, "reason": "certified"}
            if criterion == "D":
                out["ratio_bound_certified"] = _maximin_ratio_certified_d(F, w, lam, local, bounds)
            elif criterion == "A":
                out["ratio_bound_certified"] = _maximin_ratio_certified_a(F, w, lam, local, bounds)
            elif criterion == "I" and B is not None:
                out["ratio_bound_certified"] = _maximin_ratio_certified_i(F, B, w, lam, local, bounds)
            return out
        if screen:
            if criterion == "D":
                drop = _maximin_screen(sens_eval, cert["scenario_values"], local, bounds, lam, p)
            else:
                M = torch.einsum("kmi,m,kmj->kij", F[:, S], ws, F[:, S])
                drop = (_maximin_screen_a(sens_eval, cert["scenario_values"], local, bounds, lam, M)
                        if criterion == "A" else _maximin_screen_i(sens_eval, cert["scenario_values"], local, bounds, lam, M, B))
                chol = None
                def _lev_fn(sel):
                    nonlocal chol
                    if chol is None:
                        chol = torch.linalg.cholesky(M)
                    sel_eval = eval_idx[sel]
                    return torch.cat([torch.linalg.solve_triangular(chol, F[:, sel_eval[c:c + 100_000]].transpose(-1, -2), upper=False).square().sum(1)
                                      for c in range(0, int(sel_eval.numel()), 100_000)], dim=1)
                drop = drop | _maximin_screen_lev(sens_eval, cert["scenario_values"], local, bounds, lam, _lev_fn)
            if bool(drop.any()):
                alive[eval_idx[drop]] = False
                if s_anc is not None:
                    kept = alive[idx]
                    s_anc, Dm_anc = s_anc[kept], Dm_anc[kept]
                idx = alive.nonzero().flatten()
        keep = S[ws > 1e-9]
        pk = torch.nonzero((h[1:-1] >= h[:-2]) & (h[1:-1] >= h[2:]) & (h[1:-1] > thresh)).flatten() + 1
        pk_top = pk[h[pk].argsort(descending=True)[:add]]
        v = h.topk(min(add * 5, m)).indices
        add_idx = torch.cat((pk_top, v[h[v] > thresh]))[:add] if len(pk_top) < add else pk_top
        S_new = torch.cat((keep, add_idx)).unique()
        if screen:
            S_new = S_new[alive[S_new]]
        if len(S_new) == len(S) and bool((S_new == S).all()):
            break
        S = S_new
    out = {**best, "iterations": total_iters, "reason": "max_iter"}
    if screen:
        out["screened"] = int((~alive).sum().item())
    if criterion == "D":
        out["ratio_bound_certified"] = _maximin_ratio_certified_d(F, out["weights"], out["lam"], local, bounds)
    elif criterion == "A":
        out["ratio_bound_certified"] = _maximin_ratio_certified_a(F, out["weights"], out["lam"], local, bounds)
    elif criterion == "I" and B is not None:
        out["ratio_bound_certified"] = _maximin_ratio_certified_i(F, B, out["weights"], out["lam"], local, bounds)
    return out
