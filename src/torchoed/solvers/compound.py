"""Weighted-compound and epsilon-constraint D/A/I approximate designs (docs/P15_GATE.md §257)."""

from collections.abc import Callable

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


def front_bound(objectives: torch.Tensor, lambdas: torch.Tensor, gaps: torch.Tensor) -> dict[str, torch.Tensor | float]:
    """Compute the §260 (a) directed additive front tolerance delta from weighted D-A solves; float64, not outward-rounded."""
    if (not isinstance(objectives, torch.Tensor) or objectives.dtype != torch.float64 or objectives.ndim != 2
            or objectives.shape[1] != 2 or objectives.shape[0] < 2 or not bool(torch.isfinite(objectives).all())):
        raise ValueError("objectives must be finite float64 (K, 2) with K >= 2")
    K = int(objectives.shape[0])
    if (not isinstance(lambdas, torch.Tensor) or lambdas.dtype != torch.float64 or lambdas.shape != (K,)
            or not bool(torch.isfinite(lambdas).all()) or float(lambdas[0].item()) != 0.0
            or float(lambdas[-1].item()) != 1.0 or not bool((lambdas[1:] > lambdas[:-1]).all())
            or not isinstance(gaps, torch.Tensor) or gaps.dtype != torch.float64 or gaps.shape != (K,)
            or not bool(torch.isfinite(gaps).all()) or bool((gaps < 0.0).any())):
        raise ValueError("lambdas must increase from 0 to 1 and gaps must be finite nonnegative float64 (K,)")
    bs = ((torch.stack((lambdas, 1.0 - lambdas), dim=1) * objectives).sum(dim=1) + gaps).tolist()
    lams = lambdas.tolist()
    pts = sorted([(float(objectives[j, 0].item()), float(objectives[j, 1].item())) for j in range(K)], key=lambda t: (t[0], -t[1]))
    nd, best_y = [], -float("inf")
    for x, y in reversed(pts):
        if y > best_y + 1e-15:
            nd.append((x, y))
            best_y = y
    hull: list[tuple[float, float]] = []
    for p in reversed(nd):
        while len(hull) >= 2 and (hull[-1][0] - hull[-2][0]) * (p[1] - hull[-1][1]) - (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-1][0]) >= -1e-15:
            hull.pop()
        hull.append(p)
    normals_list = [(1.0, 0.0), (0.0, 1.0)] + [((ay - by) / (bx - ax + ay - by), (bx - ax) / (bx - ax + ay - by))
                                               for (ax, ay), (bx, by) in zip(hull[:-1], hull[1:]) if bx - ax > 1e-15 and ay - by > 1e-15]
    excess_list = []
    for n_d, n_a in normals_list:
        u_n = min([bs[j] for j in range(K) if abs(lams[j] - n_d) <= 1e-15] + [
            ((lams[k] - n_d) * bs[j] + (n_d - lams[j]) * bs[k]) / (lams[k] - lams[j])
            for j in range(K) if lams[j] < n_d for k in range(j + 1, K) if lams[k] > n_d
        ])
        excess_list.append(u_n - float((n_d * objectives[:, 0] + n_a * objectives[:, 1]).max().item()))
    normals = torch.tensor(normals_list, dtype=torch.float64, device=objectives.device)
    excess = torch.tensor(excess_list, dtype=torch.float64, device=objectives.device)
    idx = int(excess.argmax().item())
    return {"delta": max(0.0, float(excess[idx].item())), "normals": normals, "excess": excess, "next_lambda": float(normals[idx, 0].item())}


def _cost_dual_gap(d: torch.Tensor, costs: torch.Tensor, budget: float) -> tuple[float, float]:
    dc, dd = costs[:, None] - costs[None, :], d[:, None] - d[None, :]
    mask = dc.abs() > 1e-15
    ratios = torch.where(mask, dd / torch.where(mask, dc, torch.ones_like(dc)), torch.zeros_like(dc))
    cand = torch.cat((d.new_zeros(1), ratios[mask & (ratios > 0.0) & torch.isfinite(ratios)]))
    vals = (d[None, :] - cand[:, None] * costs[None, :]).max(dim=1).values - 1.0 + cand * budget
    best = int(vals.argmin().item())
    return max(0.0, float(vals[best].item())), float(cand[best].item())


def cost_constrained_d_design(
    F: torch.Tensor, costs: torch.Tensor, budget: float, *, tol: float = 1e-10, max_iter: int = 20_000,
) -> dict[str, torch.Tensor | float | int | bool]:
    """Maximize D-optimality subject to c^T xi <= budget via §260 (b) away-step FW and dual certificate; float64, not outward-rounded."""
    if (not isinstance(F, torch.Tensor) or F.dtype != torch.float64 or F.ndim != 2
            or F.shape[1] < 1 or F.shape[0] < F.shape[1] or not bool(torch.isfinite(F).all())):
        raise ValueError("F must be finite float64 (m, p) with m >= p >= 1")
    m, p, bud, dev = int(F.shape[0]), int(F.shape[1]), float(budget) if not isinstance(budget, bool) and isinstance(budget, (int, float)) else float("nan"), F.device
    if (not isinstance(costs, torch.Tensor) or costs.dtype != torch.float64 or costs.shape != (m,)
            or not bool(torch.isfinite(costs).all()) or not bool((costs > 0.0).all()) or not _finite(bud) or bud <= float(costs.min().item())):
        raise ValueError("costs must be finite positive float64 (m,) with min(costs) < budget")
    c_l = costs.tolist()
    cheap = [i for i in range(m) if c_l[i] <= bud]
    exp_i = [j for j in range(m) if c_l[j] > bud]
    verts = [(i, i, 1.0) for i in cheap] + [(i, j, (c_l[j] - bud) / (c_l[j] - c_l[i])) for i in cheap if c_l[i] < bud for j in exp_i]
    vi, vj = torch.tensor([v[0] for v in verts], dtype=torch.int64, device=dev), torch.tensor([v[1] for v in verts], dtype=torch.int64, device=dev)
    vw = torch.tensor([v[2] for v in verts], dtype=torch.float64, device=dev)
    i0 = int(costs.argmin().item())
    init_vs = list(range(len(cheap))) + [k for k, (a, _, _) in enumerate(verts) if k >= len(cheap) and a == i0]
    active: dict[int, float] = {v: 1.0 / len(init_vs) for v in init_vs}
    xi = torch.zeros(m, dtype=torch.float64, device=dev)
    for v, wt in active.items():
        a, b, wa = verts[v]
        xi[a] += wt * wa
        xi[b] += wt * (1.0 - wa)
    iters = 0
    while True:
        M = (F * xi[:, None]).T @ F
        L = torch.linalg.cholesky(0.5 * (M + M.T))
        d = ((F @ torch.cholesky_inverse(L)) * F).sum(dim=1) / p
        ell_d = float(2.0 * L.diagonal().log().sum().item() / p)
        gap, nu = _cost_dual_gap(d, costs, bud)
        if gap <= tol or iters >= max_iter:
            return {"weights": xi, "information": M, "objective": ell_d, "cost": float((costs * xi).sum().item()),
                    "nu": nu, "gap": gap, "certified": gap <= tol, "iterations": iters}
        v_scores = vw * d[vi] + (1.0 - vw) * d[vj]
        v_fw, v_aw = int(v_scores.argmax().item()), min(active, key=lambda v: float(v_scores[v].item()))
        z_fw, z_aw = torch.zeros(m, dtype=torch.float64, device=dev), torch.zeros(m, dtype=torch.float64, device=dev)
        a, b, wa = verts[v_fw]; z_fw[a] += wa; z_fw[b] += 1.0 - wa
        a, b, wa = verts[v_aw]; z_aw[a] += wa; z_aw[b] += 1.0 - wa
        d_fw, d_aw = z_fw - xi, xi - z_aw
        is_fw = float((d * d_fw).sum().item()) >= float((d * d_aw).sum().item()) or len(active) <= 1
        direction, hi = (d_fw, 1.0 - 1e-12) if is_fw else (d_aw, active[v_aw] / max(1.0 - active[v_aw], 1e-15))
        Delta = (F * direction[:, None]).T @ F
        S = torch.linalg.solve_triangular(L, torch.linalg.solve_triangular(L, Delta, upper=False).T, upper=False)
        mu = torch.linalg.eigvalsh(0.5 * (S + S.T))
        if float(mu.min().item()) < 0.0:
            hi = min(hi, (1.0 - 1e-12) / (-float(mu.min().item())))
        if hi <= 0.0:
            return {"weights": xi, "information": M, "objective": ell_d, "cost": float((costs * xi).sum().item()),
                    "nu": nu, "gap": gap, "certified": gap <= tol, "iterations": iters}
        if float((mu / (1.0 + hi * mu)).sum().item()) >= 0.0:
            alpha = hi
        else:
            lo, up = 0.0, hi
            for _ in range(50):
                mid = 0.5 * (lo + up)
                lo, up = (mid, up) if float((mu / (1.0 + mid * mu)).sum().item()) > 0.0 else (lo, mid)
            alpha = 0.5 * (lo + up)
        xi = (xi + alpha * direction).clamp_min(0.0)
        xi = xi / xi.sum()
        if is_fw:
            active = {v: (1.0 - alpha) * wt for v, wt in active.items() if (1.0 - alpha) * wt > 1e-15}
            active[v_fw] = active.get(v_fw, 0.0) + alpha
        else:
            active = {v: nw for v, wt in active.items() if (nw := (1.0 + alpha) * wt - (alpha if v == v_aw else 0.0)) > 1e-15}
        iters += 1


def cost_front_bound(
    budgets: torch.Tensor, values: torch.Tensor, slopes: torch.Tensor, certificates: torch.Tensor,
) -> dict[str, torch.Tensor | float]:
    """Compute the §262 (b)-(c) certified sandwich gap U - L0 and next bisection budget."""
    K = int(budgets.shape[0])
    intercepts = values + certificates - slopes * budgets
    d_slope = slopes[:, None] - slopes[None, :]
    tri = torch.triu(torch.ones((K, K), dtype=torch.bool, device=budgets.device), diagonal=1)
    distinct = tri & (d_slope.abs() > 1e-15)
    intersections = (intercepts[None, :] - intercepts[:, None])[distinct] / d_slope[distinct]
    interval_gaps = budgets.new_empty(K - 1)
    for j in range(K - 1):
        b0, b1 = budgets[j], budgets[j + 1]
        inside = intersections[(intersections > b0) & (intersections < b1)]
        pts = torch.cat((b0.reshape(1), inside, b1.reshape(1)))
        upper = (intercepts[:, None] + slopes[:, None] * pts[None, :]).min(dim=0).values
        lower = values[j] + (values[j + 1] - values[j]) * ((pts - b0) / (b1 - b0))
        interval_gaps[j] = (upper - lower).max().clamp_min(0.0)
    idx = int(interval_gaps.argmax().item())
    return {
        "gap": float(interval_gaps[idx].item()),
        "interval_gaps": interval_gaps,
        "next_budget": float((0.5 * (budgets[idx] + budgets[idx + 1])).item()),
    }


def robust_compound_design(
    F: torch.Tensor, v: torch.Tensor, lam: float, *, references: torch.Tensor | None = None,
    tol: float = 1e-8, max_iter: int = 20_000,
) -> dict[str, torch.Tensor | float | int | bool]:
    """Compute a §264 robust (maximin over scenarios) D-A design and scenario-weighted certificate.

    Uses the damped multiplicative step ξ⊙√g with η_k = 10/√(k+1); the certificate is step-independent (§264 (b)), and the undamped step misses the §264 (c) 1e-6 tolerance in 20 000 iterations.
    """
    if F.dtype != torch.float64 or F.ndim != 2 or F.shape[0] < F.shape[1] or not bool(torch.isfinite(F).all()):
        raise ValueError("F must be finite float64 (m, p) with m >= p")
    m, p, dev = int(F.shape[0]), int(F.shape[1]), F.device
    if v.dtype != torch.float64 or v.ndim != 2 or v.shape[1] != m or not bool(torch.isfinite(v).all()) or not bool((v > 0.0).all()):
        raise ValueError("v must be finite positive float64 (S, m)")
    S, lam_f = int(v.shape[0]), float(lam)
    if not _finite(lam_f) or not (0.0 <= lam_f <= 1.0) or max_iter < 1:
        raise ValueError("invalid lam or max_iter")
    if references is None:
        from .approximate import approximate_design
        refs = F.new_empty((S, 2, 2))
        for s in range(S):
            Fs = v[s].sqrt()[:, None] * F
            rd = approximate_design(Fs, "D", tol=1e-12)
            Md = (Fs * rd["weights"][:, None]).T @ Fs
            Ld = torch.linalg.cholesky(0.5 * (Md + Md.T))
            lo_d = float(2.0 * Ld.diagonal().log().sum().item() / p)
            refs[s, 0, 0], refs[s, 0, 1] = lo_d, lo_d - _log(float(rd["efficiency_bound"]))
            ra = approximate_design(Fs, "A", tol=1e-12)
            Ma = (Fs * ra["weights"][:, None]).T @ Fs
            La = torch.linalg.cholesky(0.5 * (Ma + Ma.T))
            lo_a = -_log(float(torch.cholesky_inverse(La).diagonal().sum().item()))
            refs[s, 1, 0], refs[s, 1, 1] = lo_a, lo_a - _log(float(ra["efficiency_bound"]))
    else:
        if references.dtype != torch.float64 or references.shape != (S, 2, 2) or not bool(torch.isfinite(references).all()) or bool((references[:, :, 0] > references[:, :, 1]).any()):
            raise ValueError("references must be finite float64 (S, 2, 2) with lower <= upper")
        refs = references.to(device=dev)

    L_D_lo, L_D_hi, L_A_lo, L_A_hi = refs[:, 0, 0], refs[:, 0, 1], refs[:, 1, 0], refs[:, 1, 1]
    xi = F.new_full((m,), 1.0 / m)
    pi_D, pi_A = F.new_full((S,), 1.0 / S), F.new_full((S,), 1.0 / S)
    pi_D_bar, pi_A_bar = pi_D.clone(), pi_A.clone()

    for k in range(max_iter + 1):
        M_s = torch.einsum("si,ij,ik->sjk", v * xi[None, :], F, F)
        L_s = torch.linalg.cholesky(0.5 * (M_s + M_s.mT))
        Minv_s = torch.cholesky_inverse(L_s)
        FM = torch.einsum("ij,sjk->sik", F, Minv_s)
        dD = v * (FM * F[None, :, :]).sum(dim=-1) / p
        T_s = Minv_s.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        dA = v * FM.square().sum(dim=-1) / T_s[:, None]
        ell_D, ell_A = 2.0 * L_s.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1) / p, -T_s.log()
        eD_lo, eD_hi, eA_lo, eA_hi = ell_D - L_D_lo, ell_D - L_D_hi, ell_A - L_A_lo, ell_A - L_A_hi
        psi_D, psi_A = float(eD_hi.min().item()), float(eA_hi.min().item())
        phi = lam_f * psi_D + (1.0 - lam_f) * psi_A

        def _cert(pD: torch.Tensor, pA: torch.Tensor) -> tuple[float, torch.Tensor]:
            h = (lam_f * float((pD * eD_lo).sum().item()) if lam_f > 0.0 else 0.0) + ((1.0 - lam_f) * float((pA * eA_lo).sum().item()) if lam_f < 1.0 else 0.0)
            g = (lam_f * (pD @ dD) if lam_f > 0.0 else F.new_zeros(m)) + ((1.0 - lam_f) * (pA @ dA) if lam_f < 1.0 else F.new_zeros(m))
            return h - phi + _log1p(float(g.max().item()) - 1.0), g

        G_cur, g_cur = _cert(pi_D, pi_A)
        G_bar, _ = _cert(pi_D_bar, pi_A_bar)
        G, out_pD, out_pA = (G_cur, pi_D, pi_A) if G_cur <= G_bar else (G_bar, pi_D_bar, pi_A_bar)
        if G <= tol or k == max_iter:
            return {
                "weights": xi, "objectives": F.new_tensor([psi_D, psi_A]), "value": phi, "gap": G,
                "pi_D": out_pD, "pi_A": out_pA, "iterations": k, "converged": G <= tol,
            }
        xi = xi * g_cur.clamp_min(0.0).sqrt()
        xi = xi / xi.sum()
        eta = 10.0 / ((k + 1) ** 0.5)
        if lam_f > 0.0:
            pi_D = pi_D * torch.exp(-eta * (eD_lo - eD_lo.min()))
            pi_D = pi_D / pi_D.sum()
            pi_D_bar = pi_D_bar + (pi_D - pi_D_bar) / (k + 2)
        if lam_f < 1.0:
            pi_A = pi_A * torch.exp(-eta * (eA_lo - eA_lo.min()))
            pi_A = pi_A / pi_A.sum()
            pi_A_bar = pi_A_bar + (pi_A - pi_A_bar) / (k + 2)


def _project_simplex(v: torch.Tensor) -> torch.Tensor:
    u, _ = torch.sort(v, descending=True)
    cssv = torch.cumsum(u, dim=0) - 1.0
    ind = torch.arange(1, v.numel() + 1, dtype=v.dtype, device=v.device)
    rho = int(torch.nonzero(u - cssv / ind > 0, as_tuple=False)[-1].item())
    theta = cssv[rho] / (rho + 1)
    return (v - theta).clamp_min(0.0)


def _solve_q(b: torch.Tensor, V: torch.Tensor, lam_e: float, e: float, q_steps: int) -> torch.Tensor:
    r = int(V.shape[1])
    if r == 1:
        return V.new_ones((1, 1))
    Q = torch.eye(r, dtype=V.dtype, device=V.device) / r
    G = lam_e * float(V.square().sum(dim=1).max().item()) / e
    if G == 0.0 or q_steps <= 0:
        return Q
    step = (2.0 ** 0.5) / (G * (q_steps ** 0.5))
    best_Q, best_val = Q, float("inf")
    for _ in range(q_steps):
        psi = b + lam_e * ((V @ Q) * V).sum(dim=1) / e
        i_star = int(psi.argmax().item())
        val = float(psi[i_star].item())
        if val < best_val:
            best_val, best_Q = val, Q
        v_star = V[i_star]
        Q_next = Q - step * (lam_e / e) * torch.outer(v_star, v_star)
        ev, Uq = torch.linalg.eigh(0.5 * (Q_next + Q_next.T))
        Q = (Uq * _project_simplex(ev)[None, :]) @ Uq.T
    psi = b + lam_e * ((V @ Q) * V).sum(dim=1) / e
    return Q if float(psi.max().item()) < best_val else best_Q


def _eval_compound_e(
    F: torch.Tensor, xi: torch.Tensor, lam: tuple[float, float, float], eps: float | None, q_steps: int,
) -> dict[str, torch.Tensor | float | int | tuple[float, float, float]]:
    p = F.shape[1]
    M = (F * xi[:, None]).T @ F
    M_sym = 0.5 * (M + M.T)
    L = torch.linalg.cholesky(M_sym)
    Minv = torch.cholesky_inverse(L)
    FM = F @ Minv
    d, a, tr_minv = (FM * F).sum(dim=1), FM.square().sum(dim=1), Minv.diagonal().sum()
    ell_d, ell_a = float(2.0 * L.diagonal().log().sum().item() / p), float(-tr_minv.log().item())
    b = lam[0] * (d / p) + lam[1] * (a / tr_minv)
    if lam[2] == 0.0:
        ell_e, r, Q, psi = float("nan"), 0, F.new_empty((0, 0)), b
        gap = _log(float(psi.max().item()))
    else:
        evals, evecs = torch.linalg.eigh(M_sym)
        e = float(evals[0].item())
        ell_e = _log(e)
        eps_val = float(eps) if eps is not None else 1e-9 * float(evals[-1].item())
        U = evecs[:, evals <= evals[0] + eps_val]
        r = int(U.shape[1])
        V = F @ U
        Q = _solve_q(b, V, lam[2], e, q_steps)
        E = U @ Q @ U.T
        h = float((E * M_sym).sum().item())
        psi = b + lam[2] * (((V @ Q) * V).sum(dim=1) / h)
        gap = _log(float(psi.max().item())) + lam[2] * _log(h / e)
    val = (lam[0] * ell_d if lam[0] > 0.0 else 0.0) + (lam[1] * ell_a if lam[1] > 0.0 else 0.0) + (lam[2] * ell_e if lam[2] > 0.0 else 0.0)
    return {"weights": xi, "information": M, "objectives": (ell_d, ell_a, ell_e), "value": val,
            "sensitivity": psi, "gap": gap, "multiplicity": r, "Q": Q}


def compound_e_design(
    F: torch.Tensor, weights: tuple[float, float, float], *, eps: float | None = None,
    init: torch.Tensor | None = None, tol: float = 1e-8, max_iter: int = 20_000, q_steps: int = 50,
) -> dict[str, torch.Tensor | float | int | bool]:
    """Compute a weighted-compound D/A/E design with the §266 per-design gap certificate.

    The §266 (a) certificate is valid at every iterate; float64 evaluation is not outward-rounded and no convergence claim is made.
    """
    if (not isinstance(F, torch.Tensor) or F.dtype != torch.float64 or F.ndim != 2
            or F.shape[1] < 1 or F.shape[0] < F.shape[1] or not bool(torch.isfinite(F).all())):
        raise ValueError("F must be finite float64 (m, p) with m >= p >= 1")
    lam = tuple(float(v) for v in weights)
    if len(lam) != 3 or any(not _finite(v) or v < 0.0 for v in lam) or abs(sum(lam) - 1.0) > 1e-12:
        raise ValueError("weights must be 3 nonnegative finite floats summing to 1")
    m = F.shape[0]
    xi = F.new_full((m,), 1.0 / m) if init is None else init.to(dtype=torch.float64, device=F.device).clone()
    cur = _eval_compound_e(F, xi, lam, eps, q_steps)
    best, iters = cur, 0
    while cur["gap"] > tol and iters < max_iter:
        xi = xi * cur["sensitivity"].clamp_min(0.0).sqrt()
        xi = xi / xi.sum()
        iters += 1
        cur = _eval_compound_e(F, xi, lam, eps, q_steps)
        if cur["gap"] < best["gap"]:
            best = cur
    return {**best, "certified": best["gap"] <= tol, "iterations": iters}


def _eval_dae(F: torch.Tensor, xi: torch.Tensor, lam: tuple[float, float, float]) -> tuple[torch.Tensor, float]:
    M = (F * xi[:, None]).T @ F
    M_sym = 0.5 * (M + M.T)
    L = torch.linalg.cholesky(M_sym)
    ell_d = float(2.0 * L.diagonal().log().sum().item() / F.shape[1])
    ell_a = float(-torch.cholesky_inverse(L).diagonal().sum().log().item())
    ell_e = float(torch.linalg.eigvalsh(M_sym)[0].log().item())
    val = (lam[0] * ell_d if lam[0] > 0.0 else 0.0) + (lam[1] * ell_a if lam[1] > 0.0 else 0.0) + (lam[2] * ell_e if lam[2] > 0.0 else 0.0)
    return F.new_tensor([ell_d, ell_a, ell_e]), val


def round_compound_design(
    F: torch.Tensor, weights: torch.Tensor, n: int, lam: tuple[float, float, float], gap: float,
) -> dict[str, torch.Tensor | float]:
    """Round a continuous compound D/A/E design to n runs with §271 (a)-(b) loss certificate; float64, not outward-rounded.

    Merges identical candidate rows onto the lowest index and uses the §271(a) maximal-rho rule when n < support size.
    """
    from ..certificates.rounding import efficient_rounding

    lam_t = tuple(float(v) for v in lam)
    if len(lam_t) != 3 or any(not _finite(v) or v < 0.0 for v in lam_t) or abs(sum(lam_t) - 1.0) > 1e-12:
        raise ValueError("lam must be 3 nonnegative finite floats summing to 1")
    gap_f = float(gap)
    if not _finite(gap_f) or gap_f < 0.0:
        raise ValueError("gap must be a finite nonnegative float")
    if type(n) is not int or n < int(F.shape[1]):
        raise ValueError("n must be an integer >= p")
    upper = _eval_dae(F, weights, lam_t)[1] + gap_f
    clean = torch.where(weights > 1e-6 * weights.max(), weights, torch.zeros_like(weights))
    clean = clean / clean.sum()
    _, inv = torch.unique(F, dim=0, return_inverse=True)
    merged = torch.zeros_like(clean)
    for g in range(int(inv.max().item()) + 1):
        idx = (inv == g).nonzero(as_tuple=False).flatten()
        merged[idx[0]] = clean[idx].sum()
    clean = merged
    _eval_dae(F, clean, lam_t)
    support = (clean > 0.0).nonzero(as_tuple=False).flatten()
    if n >= int(support.numel()):
        rd = efficient_rounding(clean, n)
        counts, rho = rd["counts"], float(rd["epsilon"])
    else:
        w_s = clean[support]
        c = torch.zeros_like(w_s, dtype=torch.int64)
        for _ in range(n):
            c[int((c.to(torch.float64) / w_s).argmin().item())] += 1
        counts = torch.zeros_like(clean, dtype=torch.int64)
        counts[support] = c
        rho = float((c.to(torch.float64) / (n * w_s)).min().item())
    objectives, value = _eval_dae(F, counts.to(torch.float64) / n, lam_t)
    return {"counts": counts, "objectives": objectives, "value": value, "upper": upper,
            "loss": max(0.0, upper - value), "rho": rho}


def integer_front_bound(
    objectives: torch.Tensor, lambdas: torch.Tensor, uppers: torch.Tensor,
) -> dict[str, torch.Tensor | float]:
    """Compute the §271 (c) integer front tolerance delta for n-run designs; float64, not outward-rounded.

    Not certified: that any returned point is itself non-dominated, or how many non-dominated n-run designs exist.
    """
    if (not isinstance(objectives, torch.Tensor) or objectives.dtype != torch.float64 or objectives.ndim != 2
            or objectives.shape[1] != 2 or objectives.shape[0] < 1 or not bool(torch.isfinite(objectives).all())):
        raise ValueError("objectives must be finite float64 (K, 2) with K >= 1")
    Q = int(lambdas.shape[0]) if isinstance(lambdas, torch.Tensor) and lambdas.ndim == 1 else 0
    if (not isinstance(lambdas, torch.Tensor) or lambdas.dtype != torch.float64 or lambdas.ndim != 1 or Q < 2
            or not bool(torch.isfinite(lambdas).all()) or float(lambdas[0].item()) != 0.0
            or float(lambdas[-1].item()) != 1.0 or not bool((lambdas[1:] > lambdas[:-1]).all())
            or not isinstance(uppers, torch.Tensor) or uppers.dtype != torch.float64 or uppers.shape != (Q,)
            or not bool(torch.isfinite(uppers).all())):
        raise ValueError("lambdas must increase from 0 to 1 and uppers must be finite float64 (Q,)")
    pts = sorted([(float(objectives[i, 0]), float(objectives[i, 1])) for i in range(objectives.shape[0])], key=lambda t: (-t[0], -t[1]))
    nd, best_y = [], -float("inf")
    for x, y in pts:
        if y > best_y:
            nd.append((x, y))
            best_y = y
    nd.reverse()
    M, lams, ups = len(nd), lambdas.tolist(), uppers.tolist()
    best_delta, best_lam = -float("inf"), 0.0
    for j in range(M + 1):
        r1, r2 = (float("-inf") if j == 0 else nd[j - 1][0]), (float("-inf") if j == M else nd[j][1])
        c_val, c_lam = min(
            (u - (0.0 if l1 == 0.0 else (float("-inf") if j == 0 else l1 * r1))
             - (0.0 if l1 == 1.0 else (float("-inf") if j == M else (1.0 - l1) * r2)), l1)
            for l1, u in zip(lams, ups)
        )
        if c_val > best_delta:
            best_delta, best_lam = c_val, c_lam
    return {"delta": max(0.0, best_delta), "next_lambda": best_lam,
            "points": torch.tensor(nd, dtype=torch.float64, device=objectives.device)}


def sandwich_front_bound(
    oracle: Callable[[float], tuple[float, torch.Tensor]], *, max_queries: int = 64, tol: float = 0.0,
) -> dict[str, torch.Tensor | float | int]:
    """§340 (e) sandwich weight selection (float64, not outward-rounded); ``delta`` is §271 (c) for the queried points.
    By §343 (a) no transcript-only certificate forces extreme-supported coverage to 0 under inexact uppers.
    ``gap`` bounds δ − δ([0, 1], points) by §340 (a)/(c) in real arithmetic, not the hull-limit gap δ − δ_true."""
    if max_queries < 2 or not _finite(tol) or tol < 0.0:
        raise ValueError("max_queries must be >= 2 and tol must be finite and >= 0")

    def _query(t: float) -> tuple[float, float, float, float]:
        u, z = oracle(t)
        u_f = float(u)
        if not _finite(u_f) or not isinstance(z, torch.Tensor) or z.shape != (2,) or not bool(torch.isfinite(z).all()):
            raise ValueError("oracle must return finite (u, z) with z of shape (2,)")
        z1, z2 = float(z[0].item()), float(z[1].item())
        if u_f < t * z1 + (1.0 - t) * z2 - 1e-12 * max(1.0, abs(u_f)):
            raise ValueError("inconsistent oracle: upper bound below feasible scalarised value")
        return (t, u_f, z1, z2)

    rows = [_query(0.0), _query(1.0)]
    best_e = 0.0
    while True:
        best_e, best_i, best_t = -1.0, 0, 0.5
        for i in range(len(rows) - 1):
            a, ua, za1, za2 = rows[i]
            b, ub, zb1, zb2 = rows[i + 1]
            ga, gb = za1 - za2, zb1 - zb2
            ts = (zb2 - za2) / (ga - gb) if ga != gb else a
            has_ts = a < ts < b
            cands = (a, b, ts) if has_ts else (a, b)
            e_ab = 0.0
            for t in cands:
                hu = ua + (ub - ua) * (t - a) / (b - a)
                lo = max(t * za1 + (1.0 - t) * za2, t * zb1 + (1.0 - t) * zb2)
                if hu - lo > e_ab:
                    e_ab = hu - lo
            if e_ab > best_e:
                best_e, best_i, best_t = e_ab, i, (ts if has_ts else 0.5 * (a + b))
        if len(rows) >= max_queries or best_e <= tol:
            break
        a, b = rows[best_i][0], rows[best_i + 1][0]
        if not (a < best_t < b):
            break
        rows.insert(best_i + 1, _query(best_t))

    lambdas = torch.tensor([r[0] for r in rows], dtype=torch.float64)
    uppers = torch.tensor([r[1] for r in rows], dtype=torch.float64)
    points = torch.tensor([[r[2], r[3]] for r in rows], dtype=torch.float64)
    delta = float(integer_front_bound(points, lambdas, uppers)["delta"])
    return {"lambdas": lambdas, "uppers": uppers, "points": points, "delta": delta,
            "gap": 0.0 if best_e <= 0.0 else float(best_e), "queries": len(rows)}
