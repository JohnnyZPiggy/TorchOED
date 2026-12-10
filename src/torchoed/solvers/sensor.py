"""Relaxed D-optimal sensor placement via small-side log-det (§198 (a))."""
import torch


def _finite(x: float) -> bool:
    return x == x and abs(x) != float("inf")


_WOODBURY_REFRESH = 50


def _psi_grad_z(K: torch.Tensor, w: torch.Tensor, inv_s2: float) -> tuple[float, torch.Tensor, torch.Tensor]:
    s = w.clamp_min(0.0).sqrt()
    m = K.shape[0]
    A = torch.eye(m, dtype=K.dtype, device=K.device) + inv_s2 * (s.unsqueeze(1) * K * s.unsqueeze(0))
    L = torch.linalg.cholesky(A)
    psi = float(2.0 * torch.diagonal(L).log().sum())
    Z = torch.linalg.solve_triangular(L, s.unsqueeze(1) * K, upper=False)
    grad = inv_s2 * (torch.diagonal(K) - inv_s2 * Z.square().sum(dim=0))
    return psi, grad, Z


def _psi_grad_r(K: torch.Tensor, w: torch.Tensor, inv_s2: float) -> tuple[float, torch.Tensor, torch.Tensor]:
    psi, grad, Z = _psi_grad_z(K, w, inv_s2)
    R = K - inv_s2 * (Z.T @ Z)
    return psi, grad, R


def _woodbury_step(R: torch.Tensor, psi: float, i: int, j: int, tau: float, inv_s2: float) -> tuple[float, bool]:
    s = inv_s2 * tau
    r_ii, r_ij, r_jj = float(R[i, i]), float(R[i, j]), float(R[j, j])
    det_e = (1.0 + s * r_ii) * (1.0 - s * r_jj) + s * s * r_ij * r_ij
    if not _finite(det_e) or det_e <= 0.0:
        return psi, False
    fac = s / det_e
    m00, m01, m11 = fac * (1.0 - s * r_jj), fac * (s * r_ij), -fac * (1.0 + s * r_ii)
    V = torch.stack((R[:, i], R[:, j]), dim=1)
    M = R.new_tensor([[m00, m01], [m01, m11]])
    torch.addmm(R, V @ M, V.T, beta=1.0, alpha=-1.0, out=R)
    return psi + float(torch.log(torch.tensor(det_e, dtype=torch.float64))), True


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
    psi, g, R = _psi_grad_r(K, w, inv_s2)
    since_refresh = 0
    for it in range(max_iter):
        gap = float(g.topk(k).values.sum() - (g * w).sum())
        if gap <= tol:
            if since_refresh > 0:
                psi, g, R = _psi_grad_r(K, w, inv_s2)
                since_refresh = 0
                gap = float(g.topk(k).values.sum() - (g * w).sum())
            if gap <= tol:
                return {"weights": w, "value": psi, "gap": gap, "iterations": it, "reason": "certified"}
        i = int(torch.where(w < 1.0, g, neg_inf).argmax())
        j = int(torch.where(w > 0.0, g, pos_inf).argmin())
        wi, wj = float(w[i]), float(w[j])
        t_max = min(1.0 - wi, wj)
        qii, qjj = float(g[i]), float(g[j])
        qij = inv_s2 * float(R[i, j])
        a, b = qii - qjj, qii * qjj - qij * qij
        if a - 2.0 * b * t_max >= 0.0:
            w[i] = 1.0 if 1.0 - wi <= wj else min(1.0, wi + t_max)
            w[j] = 0.0 if wj <= 1.0 - wi else max(0.0, wj - t_max)
        else:
            t = a / (2.0 * b)
            w[i], w[j] = wi + t, wj - t
        since_refresh += 1
        if since_refresh >= _WOODBURY_REFRESH:
            psi, g, R = _psi_grad_r(K, w, inv_s2)
            since_refresh = 0
        else:
            psi, ok = _woodbury_step(R, psi, i, j, float(w[i]) - wi, inv_s2)
            if ok:
                g = inv_s2 * torch.diagonal(R)
            else:
                psi, g, R = _psi_grad_r(K, w, inv_s2)
                since_refresh = 0
    psi, g = _psi_and_grad(K, w, inv_s2)
    gap = float(g.topk(k).values.sum() - (g * w).sum())
    return {"weights": w, "value": psi, "gap": gap, "iterations": max_iter,
            "reason": "certified" if gap <= tol else "max_iter"}


def _validate_U_w(U: torch.Tensor, weights: torch.Tensor, sigma: float) -> float:
    if not isinstance(U, torch.Tensor) or U.ndim != 2 or min(U.shape) < 1 or U.dtype != torch.float64 or not bool(torch.isfinite(U).all()):
        raise ValueError("U must be a finite float64 2-D tensor")
    if (not isinstance(weights, torch.Tensor) or weights.shape != (U.shape[1],) or weights.dtype != torch.float64
            or weights.device != U.device or not bool(torch.isfinite(weights).all())
            or bool((weights < 0.0).any()) or bool((weights > 1.0).any())):
        raise ValueError("weights must be a finite float64 (m,) tensor in [0, 1]")
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)) or not _finite(float(sigma)) or sigma <= 0.0:
        raise ValueError("sigma must be finite and > 0")
    return 1.0 / (float(sigma) * float(sigma))


def _lanczos_logdet_quad(U: torch.Tensor, weights: torch.Tensor, inv_s2: float,
                         Z: torch.Tensor, lanczos_steps: int, Lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    n, B = Z.shape
    j = min(lanczos_steps, n)
    znorm2 = Z.square().sum(dim=0)
    znorm = znorm2.sqrt()
    q = torch.where(znorm.unsqueeze(0) > 0.0, Z / znorm.clamp_min(1e-300).unsqueeze(0), 0.0)
    q_prev = torch.zeros_like(q)
    alpha, beta = Z.new_zeros((j, B)), Z.new_zeros((j, B))
    term_tol = 1e-14 * Lam
    terminated = znorm == 0.0
    term_step = torch.where(terminated, 0, j)
    w_col = weights.unsqueeze(1)
    for t in range(j):
        v = inv_s2 * (U @ (w_col * (U.T @ q)))
        if t > 0:
            v = v - beta[t - 1].unsqueeze(0) * q_prev
        alpha[t] = (q * v).sum(dim=0)
        v = v - alpha[t].unsqueeze(0) * q
        b_t = v.norm(dim=0)
        beta[t] = b_t
        newly = (~terminated) & (b_t <= term_tol)
        term_step = torch.where(newly, t + 1, term_step)
        terminated = terminated | newly
        if bool(terminated.all()):
            break
        q_prev = q
        q = torch.where((~terminated).unsqueeze(0), v / b_t.clamp_min(1e-300).unsqueeze(0), 0.0)

    lower, upper = Z.new_zeros((B,)), Z.new_zeros((B,))
    nt = (~terminated).nonzero(as_tuple=False).flatten()
    if nt.numel() > 0:
        T = Z.new_zeros((nt.numel(), j, j))
        idx = torch.arange(j, device=Z.device)
        T[:, idx, idx] = alpha[:, nt].T
        if j > 1:
            off = beta[:j - 1, nt].T
            T[:, idx[:-1], idx[1:]] = T[:, idx[1:], idx[:-1]] = off
        ev, V = torch.linalg.eigh(T)
        g_vals = znorm2[nt] * (V[:, 0, :].square() * torch.log1p(ev.clamp_min(0.0))).sum(dim=1)
        upper[nt] = g_vals
        r_vals = g_vals.clone()
        spd = ev[:, 0] > term_tol
        if bool(spd.any()):
            b_last = beta[j - 1, nt[spd]]
            rhs = Z.new_zeros((int(spd.sum()), j, 1))
            rhs[:, -1, 0] = b_last.square()
            delta = torch.linalg.solve(T[spd], rhs)[:, -1, 0]
            Tt = Z.new_zeros((int(spd.sum()), j + 1, j + 1))
            Tt[:, :j, :j], Tt[:, j, j] = T[spd], delta
            Tt[:, j - 1, j] = Tt[:, j, j - 1] = b_last
            evt, Vt = torch.linalg.eigh(Tt)
            r_vals[spd] = znorm2[nt[spd]] * (Vt[:, 0, :].square() * torch.log1p(evt.clamp_min(0.0))).sum(dim=1)
        lower[nt] = r_vals
    for p_idx in terminated.nonzero(as_tuple=False).flatten().tolist():
        k_t = int(term_step[p_idx])
        if k_t == 0:
            continue
        Tk = torch.diag(alpha[:k_t, p_idx])
        if k_t > 1:
            off = beta[:k_t - 1, p_idx]
            Tk = Tk + torch.diag(off, 1) + torch.diag(off, -1)
        ev, V = torch.linalg.eigh(Tk)
        lower[p_idx] = upper[p_idx] = znorm2[p_idx] * (V[0].square() * torch.log1p(ev.clamp_min(0.0))).sum()
    return lower, upper


def sensor_logdet_bounds(U: torch.Tensor, weights: torch.Tensor, *, sigma: float = 1.0, probes: int = 4000,
                         lanczos_steps: int = 10, eta: float = 0.1,
                         generator: torch.Generator | None = None) -> dict[str, float]:
    """Matrix-free Lanczos quadrature + stochastic trace bounds on Psi = log det(I + H) (§198 (b), (c)).

    Bracket [lower, upper] of Psi = log det(I + H) holds with probability >= 1 - delta
    (delta >= 1 means no guarantee); per-probe rules are exact-arithmetic bounds; float64 bounds,
    not interval certificates.
    """
    inv_s2 = _validate_U_w(U, weights, sigma)
    if (type(probes) is not int or probes < 1 or type(lanczos_steps) is not int or lanczos_steps < 1
            or isinstance(eta, bool) or not isinstance(eta, (int, float))
            or not _finite(float(eta)) or not (0.0 < float(eta) < 1.0)):
        raise ValueError("require int probes >= 1, int lanczos_steps >= 1, and finite eta in (0, 1)")
    delta = 2.0 / (probes * float(eta) * float(eta))
    Lam = float(inv_s2 * (weights * U.square().sum(dim=0)).sum())
    if Lam == 0.0:
        return {"lower": 0.0, "upper": 0.0, "delta": delta, "quad_lower": 0.0, "quad_upper": 0.0}
    n, j_eff = U.shape[0], min(lanczos_steps, U.shape[0])
    batch = max(1, min(probes, 256, 64_000_000 // max(n, 1)))
    l_sum = u_sum = 0.0
    for start in range(0, probes, batch):
        b = min(batch, probes - start)
        Z = torch.randint(0, 2, (n, b), generator=generator, device=U.device, dtype=torch.int8).to(torch.float64).mul_(2.0).sub_(1.0)
        lo, hi = _lanczos_logdet_quad(U, weights, inv_s2, Z, j_eff, Lam)
        l_sum += float(lo.sum())
        u_sum += float(hi.sum())
    l_bar, u_bar = l_sum / probes, u_sum / probes
    return {"lower": l_bar / (1.0 + float(eta)), "upper": u_bar / (1.0 - float(eta)),
            "delta": delta, "quad_lower": l_bar, "quad_upper": u_bar}


def sensor_gap_bound(U: torch.Tensor, weights: torch.Tensor, k: int, *, sigma: float = 1.0,
                     cg_tol: float = 1e-8, cg_max_iter: int = 1000) -> dict[str, torch.Tensor | float | int]:
    """Matrix-free batched-CG deterministic Frank–Wolfe gap certificate for sensor placement (§198 (d)).

    Returns gap satisfying Psi* - Psi(w) <= gap deterministically (float64 bounds, not interval certificates),
    together with per-sensor gradient intervals [grad_lower, grad_upper] and CG iteration count.
    """
    inv_s2 = _validate_U_w(U, weights, sigma)
    if (type(k) is not int or k < 1 or k > U.shape[1] or isinstance(cg_tol, bool)
            or not isinstance(cg_tol, (int, float)) or not _finite(float(cg_tol)) or cg_tol < 0.0
            or type(cg_max_iter) is not int or cg_max_iter < 1):
        raise ValueError("require int k in [1, m], finite cg_tol >= 0, and int cg_max_iter >= 1")
    w_col, X, R = weights.unsqueeze(1), torch.zeros_like(U), U.clone()
    P, u2 = R.clone(), U.square().sum(dim=0)
    u_norm, rr = u2.sqrt(), u2.clone()
    tol_vec = float(cg_tol) * u_norm
    active, cg_iters = rr.sqrt() > tol_vec, 0
    for it in range(cg_max_iter):
        if not bool(active.any()):
            break
        AP = P + inv_s2 * (U @ (w_col * (U.T @ P)))
        pAp = (P * AP).sum(dim=0)
        alpha = torch.where(active & (pAp > 0.0), rr / pAp.clamp_min(1e-300), 0.0)
        X, R = X + P * alpha.unsqueeze(0), R - AP * alpha.unsqueeze(0)
        rr_new = R.square().sum(dim=0)
        beta = torch.where(active & (rr > 0.0), rr_new / rr.clamp_min(1e-300), 0.0)
        rr, active = rr_new, rr_new.sqrt() > tol_vec
        P = torch.where(active.unsqueeze(0), R + P * beta.unsqueeze(0), 0.0)
        cg_iters = it + 1
    r_norm = (U - (X + inv_s2 * (U @ (w_col * (U.T @ X))))).norm(dim=0)
    ux, upper_cap = (U * X).sum(dim=0), inv_s2 * u2
    grad_lower = (inv_s2 * (ux - u_norm * r_norm)).clamp_min(0.0).minimum(upper_cap)
    grad_upper = (inv_s2 * (ux + u_norm * r_norm)).clamp_min(0.0).minimum(upper_cap)
    gap = float(grad_upper.topk(k).values.sum() - (weights * grad_lower).sum())
    return {"gap": gap, "grad_lower": grad_lower, "grad_upper": grad_upper, "cg_iterations": cg_iters}


def _subset_psi(L: torch.Tensor, idx: torch.Tensor) -> float:
    k = int(idx.numel())
    return float(torch.linalg.slogdet(torch.eye(k, dtype=L.dtype, device=L.device) + L[idx][:, idx]).logabsdet)


def _greedy_sensor_subset(L: torch.Tensor, k: int) -> tuple[list[int], list[float]]:
    m = L.shape[0]
    U = L.new_zeros((m, k))
    d = torch.diagonal(L).clone()
    used = torch.zeros(m, dtype=torch.bool, device=L.device)
    neg_inf = L.new_full((), float("-inf"))
    selected: list[int] = []
    gains: list[float] = []
    for t in range(k):
        j = int(torch.where(used, neg_inf, d).argmax())
        dj = float(d[j])
        if dj < -1e-12 and t > 0:
            S = torch.tensor(selected, dtype=torch.int64, device=L.device)
            Lc = torch.linalg.cholesky(torch.eye(t, dtype=L.dtype, device=L.device) + L[S][:, S])
            U[:, :t] = torch.linalg.solve_triangular(Lc, L[S], upper=False).T
            d = torch.diagonal(L) - U[:, :t].square().sum(dim=1)
            j = int(torch.where(used, neg_inf, d).argmax())
            dj = float(d[j])
        dj_pos = max(0.0, dj)
        gains.append(float(torch.log1p(L.new_tensor(dj_pos))))
        col = L[:, j] if t == 0 else L[:, j] - U[:, :t] @ U[j, :t]
        u = col / ((1.0 + dj_pos) ** 0.5)
        U[:, t] = u
        d = d - u * u
        used[j] = True
        selected.append(j)
    return selected, gains


def sensor_round(
    K: torch.Tensor, k: int, *, sigma: float = 1.0,
    weights: torch.Tensor | None = None,
    upper: float | None = None, max_swaps: int = 1000,
) -> dict[str, torch.Tensor | float | int | str]:
    """Round relaxed D-optimal sensor weights via greedy/top-k + 1-swap search (P8 gate §205).

    Greedy achieves >= (1 - 1/e) of the integer optimum Psi_int*, with no constant ratio relative to
    the relaxation (§205 (c)). When ``upper`` >= max_{W_k} Psi, ``loss = upper - value`` is an upper
    bound on Psi_int* - Psi(S) (§205 (a)); float64 bounds, not interval certificates.
    """
    if (not isinstance(K, torch.Tensor) or K.ndim != 2 or K.shape[0] != K.shape[1] or K.shape[0] < 1
            or K.dtype != torch.float64 or not bool(torch.isfinite(K).all())
            or not torch.allclose(K, K.T, rtol=1e-12, atol=1e-12)):
        raise ValueError("K must be a finite symmetric square float64 matrix")
    m = K.shape[0]
    if (type(k) is not int or k < 1 or k > m or isinstance(sigma, bool)
            or not isinstance(sigma, (int, float)) or not _finite(float(sigma)) or sigma <= 0.0
            or type(max_swaps) is not int or max_swaps < 0):
        raise ValueError("require int k in [1, m], finite sigma > 0, and int max_swaps >= 0")
    if weights is not None and (not isinstance(weights, torch.Tensor) or weights.shape != (m,)
                                or weights.device != K.device or not bool(torch.isfinite(weights).all())
                                or bool((weights < 0.0).any()) or bool((weights > 1.0).any())):
        raise ValueError("weights must be a finite (m,) tensor in [0, 1] on K.device")
    if upper is not None and (isinstance(upper, bool) or not isinstance(upper, (int, float)) or not _finite(float(upper))):
        raise ValueError("upper must be a finite float")
    L = (0.5 * (K + K.T)) / (float(sigma) * float(sigma))
    g_list, _ = _greedy_sensor_subset(L, k)
    S = torch.tensor(g_list, dtype=torch.int64, device=K.device)
    greedy_val = _subset_psi(L, S)
    topk_val, start = float("nan"), "greedy"
    if weights is not None:
        tk = torch.sort(-weights.to(torch.float64), stable=True).indices[:k]
        topk_val = _subset_psi(L, tk)
        if topk_val > greedy_val:
            S, start = tk.clone(), "topk"
    swaps, reason = 0, "local_optimum"
    if k < m:
        eye_k = torch.eye(k, dtype=L.dtype, device=L.device)
        in_S = torch.zeros(m, dtype=torch.bool, device=L.device)
        in_S[S] = True
        for _ in range(max_swaps):
            comp = (~in_S).nonzero(as_tuple=False).flatten()
            Lc = torch.linalg.cholesky(eye_k + L[S][:, S])
            Z = torch.linalg.solve_triangular(Lc, L[S], upper=False)
            q_all = torch.diagonal(L) - Z.square().sum(dim=0)
            c_ij = L[S][:, comp] - Z[:, S].T @ Z[:, comp]
            ratios = (1.0 - q_all[S])[:, None] * (1.0 + q_all[comp])[None, :] + c_ij.square()
            flat = int(ratios.argmax())
            if float(ratios.reshape(-1)[flat]) <= 1.0 + 1e-12:
                break
            ii, jj = divmod(flat, m - k)
            out_s, in_c = int(S[ii]), int(comp[jj])
            in_S[out_s], in_S[in_c] = False, True
            S[ii] = in_c
            swaps += 1
        else:
            reason = "max_swaps"
    subset = torch.sort(S).values
    value = _subset_psi(L, subset)
    loss = float("nan") if upper is None else float(upper) - value
    return {"subset": subset, "value": value, "greedy_value": greedy_val, "topk_value": topk_val,
            "start": start, "swaps": swaps, "loss": loss, "reason": reason}
