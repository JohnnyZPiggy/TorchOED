"""Relaxed D-optimal sensor placement via small-side log-det (§198 (a))."""
from collections.abc import Callable
import math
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


def _radau_step_bounds(T: torch.Tensor, b_last: torch.Tensor, znorm2: torch.Tensor,
                       term_tol: float, Lam: float, *, upper_radau: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-probe (lower, upper) quadrature rules from Jacobi matrices T (valid fallback for Lam < 5e13)."""
    k = T.shape[1]
    ev, V = torch.linalg.eigh(T)
    g_vals = znorm2 * (V[:, 0, :].square() * torch.log1p(ev.clamp_min(0.0))).sum(dim=1)
    r_vals = znorm2.new_zeros(znorm2.shape)
    spd = ev[:, 0] > term_tol
    if bool(spd.any()):
        rhs = T.new_zeros((int(spd.sum()), k, 1))
        rhs[:, -1, 0] = b_last[spd].square()
        delta = torch.linalg.solve(T[spd], rhs)[:, -1, 0]
        Tt = T.new_zeros((int(spd.sum()), k + 1, k + 1))
        Tt[:, :k, :k], Tt[:, k, k] = T[spd], delta
        Tt[:, k - 1, k] = Tt[:, k, k - 1] = b_last[spd]
        evt, Vt = torch.linalg.eigh(Tt)
        r_vals[spd] = znorm2[spd] * (Vt[:, 0, :].square() * torch.log1p(evt.clamp_min(0.0))).sum(dim=1)
    if Lam < 5e13:
        a_lo = -2.0 * term_tol
        spd_a = (~spd) & ((ev[:, 0] - a_lo) > term_tol)
        if bool(spd_a.any()):
            m_a = int(spd_a.sum())
            eye_k = torch.eye(k, device=T.device, dtype=T.dtype)
            rhs = T.new_zeros((m_a, k, 1))
            rhs[:, -1, 0] = b_last[spd_a].square()
            delta = a_lo + torch.linalg.solve(T[spd_a] - a_lo * eye_k, rhs)[:, -1, 0]
            Tt = T.new_zeros((m_a, k + 1, k + 1))
            Tt[:, :k, :k], Tt[:, k, k] = T[spd_a], delta
            Tt[:, k - 1, k] = Tt[:, k, k - 1] = b_last[spd_a]
            evt, Vt = torch.linalg.eigh(Tt)
            r_vals[spd_a] = znorm2[spd_a] * (Vt[:, 0, :].square() * torch.log1p(evt)).sum(dim=1)
    if not upper_radau:
        return r_vals, g_vals
    u_vals = g_vals.clone()
    ns_hi = (Lam - ev[:, -1]) > term_tol
    if bool(ns_hi.any()):
        m_hi = int(ns_hi.sum())
        eye_k = torch.eye(k, device=T.device, dtype=T.dtype)
        rhs = T.new_zeros((m_hi, k, 1))
        rhs[:, -1, 0] = b_last[ns_hi].square()
        delta = Lam + torch.linalg.solve(T[ns_hi] - Lam * eye_k, rhs)[:, -1, 0]
        Tt = T.new_zeros((m_hi, k + 1, k + 1))
        Tt[:, :k, :k], Tt[:, k, k] = T[ns_hi], delta
        Tt[:, k - 1, k] = Tt[:, k, k - 1] = b_last[ns_hi]
        evt, Vt = torch.linalg.eigh(Tt)
        ru = znorm2[ns_hi] * (Vt[:, 0, :].square() * torch.log1p(evt.clamp_min(0.0))).sum(dim=1)
        u_vals[ns_hi] = torch.minimum(g_vals[ns_hi], ru)
    return r_vals, u_vals


def _build_jacobi(alpha: torch.Tensor, beta: torch.Tensor, k: int, cols: torch.Tensor) -> torch.Tensor:
    T = alpha.new_zeros((cols.numel(), k, k))
    idx = torch.arange(k, device=alpha.device)
    T[:, idx, idx] = alpha[:k, cols].T
    if k > 1:
        off = beta[:k - 1, cols].T
        T[:, idx[:-1], idx[1:]] = T[:, idx[1:], idx[:-1]] = off
    return T


def _sec356_ov_bracket(V: torch.Tensor, XV: torch.Tensor, T_H: torch.Tensor,
                       v_unnorm: torch.Tensor, beta: float, M: float) -> tuple[float, float] | None:
    n, k = V.shape
    T = T_H + torch.eye(k, dtype=V.dtype, device=V.device)
    S = V.T @ V
    S = 0.5 * (S + S.T)
    evS, QS = torch.linalg.eigh(S)
    omega_inf = float((evS - 1.0).abs().max().item()) + math.ldexp(k * n, -53)
    evT, QT = torch.linalg.eigh(T)
    a = float(evT[0].item())
    if omega_inf >= 1.0 or a <= 0.0:
        return None
    normT = float(evT.abs().max().item())
    F = XV - V @ T
    F[:, -1] = F[:, -1] - v_unnorm
    phi_inf = float(torch.linalg.svdvals(F)[0].item()) + 1e-14 * normT
    vhat = v_unnorm / beta if beta > 0.0 else torch.zeros_like(v_unnorm)
    vhat_n = float(vhat.norm().item())
    Utv_n = float(((QS.T @ (V.T @ vhat)).square() / evS.clamp_min(1e-300)).sum().sqrt().item())
    normlogT = float(evT.log().abs().max().item())
    G = float(M * (QT[0].square() * evT.log()).sum().item())
    rt = math.sqrt(1.0 - omega_inf)
    d, c = omega_inf / (1.0 + rt), 1.0 / rt
    r0 = c * (abs(beta) * vhat_n + phi_inf)
    tl = 0.5 * M * r0 * r0
    Lo = M * ((2.0 * c * d * normT + c * (abs(beta) * Utv_n + phi_inf)) / min(1.0, a) + 2.0 * d * normlogT)
    return G - Lo - tl, G + Lo


def _lanczos_logdet_quad_counts(U: torch.Tensor, weights: torch.Tensor, inv_s2: float,
                                Z: torch.Tensor, lanczos_steps: int, Lam: float,
                                quad_tol: float | None = None,
                                reorth: bool = False) -> tuple[torch.Tensor, torch.Tensor, int, int]:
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
    lower, upper = Z.new_zeros((B,)), Z.new_zeros((B,))
    w_col = weights.unsqueeze(1)
    if quad_tol is None:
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
        nt = (~terminated).nonzero(as_tuple=False).flatten()
        if nt.numel() > 0:
            T = _build_jacobi(alpha, beta, j, nt)
            lower[nt], upper[nt] = _radau_step_bounds(T, beta[j - 1, nt], znorm2[nt], term_tol, Lam, upper_radau=False)
        for p_idx in terminated.nonzero(as_tuple=False).flatten().tolist():
            k_t = int(term_step[p_idx])
            if k_t == 0:
                continue
            Tk = _build_jacobi(alpha, beta, k_t, torch.tensor([p_idx], device=Z.device))[0]
            ev, V = torch.linalg.eigh(Tk)
            lower[p_idx] = upper[p_idx] = znorm2[p_idx] * (V[0].square() * torch.log1p(ev.clamp_min(0.0))).sum()
        return lower, upper, int(term_step.sum().item()), 0

    done = terminated.clone()
    matvecs = 0
    if not reorth:
        for t in range(j):
            act = (~done).nonzero(as_tuple=False).flatten()
            if act.numel() == 0:
                break
            matvecs += int(act.numel())
            q_act = q[:, act]
            v = inv_s2 * (U @ (w_col * (U.T @ q_act)))
            if t > 0:
                v = v - beta[t - 1, act].unsqueeze(0) * q_prev[:, act]
            a_t = (q_act * v).sum(dim=0)
            alpha[t, act] = a_t
            v = v - a_t.unsqueeze(0) * q_act
            b_t = v.norm(dim=0)
            beta[t, act] = b_t
            k = t + 1
            term_mask = b_t <= term_tol
            if bool(term_mask.any()):
                t_cols = act[term_mask]
                Tk = _build_jacobi(alpha, beta, k, t_cols)
                ev, V = torch.linalg.eigh(Tk)
                exact = znorm2[t_cols] * (V[:, 0, :].square() * torch.log1p(ev.clamp_min(0.0))).sum(dim=1)
                lower[t_cols] = upper[t_cols] = exact
                done[t_cols] = True
            rem_mask = ~term_mask
            if bool(rem_mask.any()):
                r_cols = act[rem_mask]
                T = _build_jacobi(alpha, beta, k, r_cols)
                r_lo, r_hi = _radau_step_bounds(T, beta[t, r_cols], znorm2[r_cols], term_tol, Lam, upper_radau=True)
                conv = (r_hi - r_lo) <= quad_tol * znorm2[r_cols]
                if t == j - 1:
                    lower[r_cols], upper[r_cols] = r_lo, r_hi
                    done[r_cols] = True
                else:
                    if bool(conv.any()):
                        c_cols = r_cols[conv]
                        lower[c_cols], upper[c_cols] = r_lo[conv], r_hi[conv]
                        done[c_cols] = True
                    keep_local = rem_mask.nonzero(as_tuple=False).flatten()[~conv]
                    if keep_local.numel() > 0:
                        k_cols = act[keep_local]
                        q_prev[:, k_cols] = q_act[:, keep_local]
                        q[:, k_cols] = v[:, keep_local] / b_t[keep_local].clamp_min(1e-300).unsqueeze(0)
        return lower, upper, matvecs, 0

    V_hist, XV_hist = Z.new_zeros((j, n, B)), Z.new_zeros((j, n, B))
    radau_excluded = 0
    for t in range(j):
        act = (~done).nonzero(as_tuple=False).flatten()
        if act.numel() == 0:
            break
        matvecs += int(act.numel())
        q_act = q[:, act]
        V_hist[t, :, act] = q_act
        v_raw = inv_s2 * (U @ (w_col * (U.T @ q_act)))
        XV_hist[t, :, act] = q_act + v_raw
        alpha[t, act] = (q_act * v_raw).sum(dim=0)
        Vk = V_hist[: t + 1, :, act]
        v = v_raw - torch.einsum("knb,kb->nb", Vk, torch.einsum("knb,nb->kb", Vk, v_raw))
        v = v - torch.einsum("knb,kb->nb", Vk, torch.einsum("knb,nb->kb", Vk, v))
        b_t = v.norm(dim=0)
        beta[t, act] = b_t
        k = t + 1
        T_all = _build_jacobi(alpha, beta, k, act)
        r_lo, r_hi = _radau_step_bounds(T_all, b_t, znorm2[act], term_tol, Lam, upper_radau=True)
        c_lo, c_hi = r_lo.clone(), r_hi.clone()
        for il, p_i in enumerate(act.tolist()):
            s_br = _sec356_ov_bracket(V_hist[:k, :, p_i].T, XV_hist[:k, :, p_i].T, T_all[il], v[:, il], float(b_t[il]), float(znorm2[p_i]))
            if s_br is not None:
                rl, rh = float(r_lo[il]), float(r_hi[il])
                slo, shi = s_br
                if not (math.isfinite(rl) and math.isfinite(rh)) or max(rl, slo) > min(rh, shi):
                    radau_excluded += 1
                    c_lo[il], c_hi[il] = slo, shi
                else:
                    c_lo[il], c_hi[il] = max(rl, slo), min(rh, shi)
        conv = (c_hi - c_lo) <= quad_tol * znorm2[act]
        fin = conv | (t == j - 1)
        if bool(fin.any()):
            fc = act[fin]
            lower[fc], upper[fc] = c_lo[fin], c_hi[fin]
            done[fc] = True
        keep = (~fin).nonzero(as_tuple=False).flatten()
        if keep.numel() > 0:
            kc = act[keep]
            q[:, kc] = v[:, keep] / b_t[keep].clamp_min(1e-300).unsqueeze(0)
    return lower, upper, matvecs, radau_excluded


def _lanczos_logdet_quad(U: torch.Tensor, weights: torch.Tensor, inv_s2: float,
                         Z: torch.Tensor, lanczos_steps: int, Lam: float,
                         quad_tol: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    lo, hi, _, _ = _lanczos_logdet_quad_counts(U, weights, inv_s2, Z, lanczos_steps, Lam, quad_tol=quad_tol)
    return lo, hi


def sensor_logdet_bounds(U: torch.Tensor, weights: torch.Tensor, *, sigma: float = 1.0, probes: int | None = 4000,
                         lanczos_steps: int = 10, quad_tol: float | None = None, eta: float = 0.1,
                         generator: torch.Generator | None = None, delta: float = 0.05,
                         gaussian: bool = False, reorth: bool = False) -> dict[str, float | int]:
    """Matrix-free Lanczos quadrature + stochastic trace bounds on Psi = log det(I + H) (§198 (b)-(c), §228, §337, §356(b)).

    Bracket [lower, upper] of Psi = log det(I + H) holds with probability >= 1 - delta
    (delta >= 1 means no guarantee); per-probe rules are exact-arithmetic bounds; float64 bounds,
    not interval certificates. When ``probes=None``, selects the §228 (b) certified Bernstein/Chebyshev
    count for the requested ``delta``; ``gaussian=True`` uses N(0, I) probes (§228 (a), (c)).
    When ``quad_tol`` is finite > 0, stops Lanczos per probe once Radau width <= quad_tol * ||z||^2 (§337 (a));
    singular-Jacobi lower Radau fallback uses node -2*term_tol (valid for Lam < 5e13; else 0).
    Setting ``reorth=True`` (requires finite ``quad_tol``) applies two-pass classical Gram-Schmidt
    reorthogonalisation and intersects the Radau bracket with the overlap-aware §356(b) bracket using
    inflated ``omega + k*n*2^-53`` and ``phi + 1e-14*||T_hat||`` (float64, CONDITIONAL: not outward-rounded).
    Storing the basis and matvec history for ``reorth=True`` uses O(j*n*B) memory per probe batch.
    Returns ``lanczos_matvecs`` (total H matvecs) and ``radau_excluded`` (empty intersections; 0 when ``reorth=False``).
    """
    inv_s2 = _validate_U_w(U, weights, sigma)
    if ((probes is not None and (type(probes) is not int or probes < 1))
            or type(lanczos_steps) is not int or lanczos_steps < 1
            or (quad_tol is not None and (isinstance(quad_tol, bool) or not isinstance(quad_tol, (int, float))
                                          or not _finite(float(quad_tol)) or float(quad_tol) <= 0.0))
            or (reorth and quad_tol is None)
            or isinstance(eta, bool) or not isinstance(eta, (int, float))
            or not _finite(float(eta)) or not (0.0 < float(eta) < 1.0)):
        raise ValueError("require int probes >= 1 (or None), int lanczos_steps >= 1, finite quad_tol > 0 (or None; required when reorth=True), and finite eta in (0, 1)")
    eta_f = float(eta)
    quad_tol_f = None if quad_tol is None else float(quad_tol)
    Lam = float(inv_s2 * (weights * U.square().sum(dim=0)).sum())
    if probes is None:
        if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not _finite(float(delta)) or not (0.0 < float(delta) < 1.0):
            raise ValueError("delta must be finite and in (0, 1) when probes is None")
        delta_out = float(delta)
        if Lam == 0.0:
            return {"lower": 0.0, "upper": 0.0, "delta": delta_out, "quad_lower": 0.0, "quad_upper": 0.0, "probes": 0, "lanczos_matvecs": 0, "radau_excluded": 0}
        b0 = float(torch.log1p(torch.tensor(Lam, dtype=torch.float64)).item())
        t0 = Lam * (b0 / Lam)
        r_hat = min(1.0, b0 / t0)
        c = 4.0 if gaussian else 16.0
        log_2d = float(torch.log(torch.tensor(2.0 / delta_out, dtype=torch.float64)).item())
        s_bern = max(1, int(torch.ceil(torch.tensor((c + 4.0 * eta_f) * r_hat * log_2d / (eta_f * eta_f), dtype=torch.float64)).item()))
        s_cheb = int(torch.ceil(torch.tensor(2.0 / (delta_out * eta_f * eta_f), dtype=torch.float64)).item())
        s_used = min(s_bern, s_cheb)
    else:
        s_used = probes
        delta_out = 2.0 / (probes * eta_f * eta_f)
        if Lam == 0.0:
            return {"lower": 0.0, "upper": 0.0, "delta": delta_out, "quad_lower": 0.0, "quad_upper": 0.0, "probes": s_used, "lanczos_matvecs": 0, "radau_excluded": 0}
    n, j_eff = U.shape[0], min(lanczos_steps, U.shape[0])
    batch = max(1, min(s_used, 256, 64_000_000 // max(n, 1)))
    l_sum = u_sum = 0.0
    total_matvecs = total_radau_excluded = 0
    for start in range(0, s_used, batch):
        b = min(batch, s_used - start)
        if gaussian:
            Z = torch.randn((n, b), generator=generator, device=U.device, dtype=torch.float64)
        else:
            Z = torch.randint(0, 2, (n, b), generator=generator, device=U.device, dtype=torch.int8).to(torch.float64).mul_(2.0).sub_(1.0)
        lo, hi, mv, r_excl = _lanczos_logdet_quad_counts(U, weights, inv_s2, Z, j_eff, Lam, quad_tol=quad_tol_f, reorth=reorth)
        l_sum += float(lo.sum())
        u_sum += float(hi.sum())
        total_matvecs += mv
        total_radau_excluded += r_excl
    l_bar, u_bar = l_sum / s_used, u_sum / s_used
    return {"lower": l_bar / (1.0 + eta_f), "upper": u_bar / (1.0 - eta_f),
            "delta": delta_out, "quad_lower": l_bar, "quad_upper": u_bar, "probes": s_used,
            "lanczos_matvecs": total_matvecs, "radau_excluded": total_radau_excluded}


def _nystrom_precond(U: torch.Tensor, w_col: torch.Tensor, inv_s2: float, rank: int,
                     generator: torch.Generator | None) -> tuple[torch.Tensor, torch.Tensor] | None:
    Omega = torch.linalg.qr(torch.randn(U.shape[0], rank, generator=generator, dtype=U.dtype, device=U.device)).Q
    Y = inv_s2 * (U @ (w_col * (U.T @ Omega)))
    y_norm = float(torch.linalg.norm(Y))
    if not bool(Y.any()) or not _finite(y_norm) or y_norm == 0.0:
        return None
    nu = torch.finfo(U.dtype).eps * y_norm
    Y_nu = Y + nu * Omega
    M = Omega.T @ Y_nu
    M = 0.5 * (M + M.T)
    L_chol, info = torch.linalg.cholesky_ex(M)
    if int(info.item()) != 0 or not bool(torch.isfinite(L_chol).all()):
        return None
    B_mat = torch.linalg.solve_triangular(L_chol, Y_nu.T, upper=False).T
    if not bool(torch.isfinite(B_mat).all()):
        return None
    U_hat, Sigma, _ = torch.linalg.svd(B_mat, full_matrices=False)
    Lam = (Sigma.square() - nu).clamp_min(0.0)
    if not (bool(torch.isfinite(U_hat).all()) and bool(torch.isfinite(Sigma).all()) and bool(torch.isfinite(Lam).all())):
        return None
    coeff = ((Lam[-1] + 1.0) / (Lam + 1.0) - 1.0).unsqueeze(1)
    return U_hat, coeff


def _block_pcg(U: torch.Tensor, w_col: torch.Tensor, inv_s2: float, Z: torch.Tensor,
               tol_vec: torch.Tensor, cg_max_iter: int,
               precond: tuple[torch.Tensor, torch.Tensor] | None) -> tuple[torch.Tensor, int]:
    X, R = torch.zeros_like(Z), Z.clone()
    if precond is None:
        P, rr = R.clone(), R.square().sum(dim=0)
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
        return X, cg_iters
    U_hat, coeff = precond
    Zr = R + U_hat @ (coeff * (U_hat.T @ R))
    P, rz = Zr.clone(), (R * Zr).sum(dim=0)
    active, cg_iters = R.square().sum(dim=0).sqrt() > tol_vec, 0
    for it in range(cg_max_iter):
        if not bool(active.any()):
            break
        AP = P + inv_s2 * (U @ (w_col * (U.T @ P)))
        pAp = (P * AP).sum(dim=0)
        alpha = torch.where(active & (pAp > 0.0), rz / pAp.clamp_min(1e-300), 0.0)
        X, R = X + P * alpha.unsqueeze(0), R - AP * alpha.unsqueeze(0)
        active = R.square().sum(dim=0).sqrt() > tol_vec
        cg_iters = it + 1
        if not bool(active.any()):
            break
        Zr = R + U_hat @ (coeff * (U_hat.T @ R))
        rz_new = (R * Zr).sum(dim=0)
        beta = torch.where(active & (rz > 0.0), rz_new / rz.clamp_min(1e-300), 0.0)
        rz = rz_new
        P = torch.where(active.unsqueeze(0), Zr + P * beta.unsqueeze(0), 0.0)
    return X, cg_iters


def sensor_gap_bound(U: torch.Tensor, weights: torch.Tensor, k: int, *, sigma: float = 1.0,
                     cg_tol: float = 1e-8, cg_max_iter: int = 1000,
                     precond_rank: int = 0, generator: torch.Generator | None = None,
                     screen: bool = False) -> dict[str, torch.Tensor | float | int]:
    """Matrix-free batched-CG deterministic Frank–Wolfe gap certificate for sensor placement (§198 (d)).

    Intersects the §198 (d) residual and quadratic gradient intervals [grad_lower, grad_upper]
    (float64 bounds, not interval certificates), returning gap >= Psi* - Psi(w) and CG iteration count.
    Setting ``precond_rank >= 1`` builds a randomized Nyström preconditioner of N(w) (setup cost:
    ``precond_rank`` matvecs, not included in ``cg_iterations``) using ``generator`` if provided.
    If the sketch is identically zero, Cholesky fails, or any factor is non-finite, falls back to
    unpreconditioned CG with no promised saving; the §198 (d) certificate remains unchanged.
    Setting ``screen=True`` additionally returns ``fixed_zero`` and ``fixed_one`` via §341(b) / §351
    (float64 comparisons without outward rounding are conditional).
    """
    inv_s2 = _validate_U_w(U, weights, sigma)
    if (type(k) is not int or k < 1 or k > U.shape[1] or isinstance(cg_tol, bool)
            or not isinstance(cg_tol, (int, float)) or not _finite(float(cg_tol)) or cg_tol < 0.0
            or type(cg_max_iter) is not int or cg_max_iter < 1
            or type(precond_rank) is not int or precond_rank < 0 or precond_rank > U.shape[0]
            or (generator is not None and not isinstance(generator, torch.Generator))
            or type(screen) is not bool):
        raise ValueError("require int k in [1, m], finite cg_tol >= 0, int cg_max_iter >= 1, int precond_rank in [0, n], generator None or torch.Generator, and bool screen")
    w_col = weights.unsqueeze(1)
    u2 = U.square().sum(dim=0)
    u_norm = u2.sqrt()
    tol_vec = float(cg_tol) * u_norm
    precond = None if precond_rank == 0 else _nystrom_precond(U, w_col, inv_s2, precond_rank, generator)
    X, cg_iters = _block_pcg(U, w_col, inv_s2, U, tol_vec, cg_max_iter, precond)
    BX = X + inv_s2 * (U @ (w_col * (U.T @ X)))
    r = U - BX
    r2, ux, upper_cap = r.square().sum(dim=0), (U * X).sum(dim=0), inv_s2 * u2
    r_norm, q = r2.sqrt(), 2.0 * ux - (X * BX).sum(dim=0)
    grad_lower = (inv_s2 * torch.maximum(ux - u_norm * r_norm, q)).clamp_min(0.0).minimum(upper_cap)
    grad_upper = (inv_s2 * torch.minimum(ux + u_norm * r_norm, q + r2)).clamp_min(0.0).minimum(upper_cap)
    gap = float(grad_upper.topk(k).values.sum() - (weights * grad_lower).sum())
    out: dict[str, torch.Tensor | float | int] = {"gap": gap, "grad_lower": grad_lower, "grad_upper": grad_upper, "cg_iterations": cg_iters}
    if screen:
        m = U.shape[1]
        if k == m:
            out["fixed_zero"] = torch.zeros(m, dtype=torch.bool, device=U.device)
            out["fixed_one"] = torch.ones(m, dtype=torch.bool, device=U.device)
        else:
            g_scr = max(0.0, gap + float(upper_cap.max()) * max(0.0, float(weights.sum()) - k))
            alpha = max(0.0, 1.0 - (2.0 * g_scr) ** 0.5)
            beta = 1.0 + g_scr + (g_scr * g_scr + 2.0 * g_scr) ** 0.5
            lo_s, hi_s = alpha * grad_lower.clamp_min(0.0), beta * grad_upper.clamp_min(0.0)
            out["fixed_zero"] = hi_s < float(lo_s.topk(k).values[-1])
            out["fixed_one"] = lo_s > float(hi_s.topk(k + 1).values[-1])
    return out


def _validate_swap_indices(idx: torch.Tensor, m: int, device: torch.device, name: str) -> torch.Tensor:
    if (not isinstance(idx, torch.Tensor) or idx.ndim != 1 or idx.device != device
            or idx.is_floating_point() or idx.is_complex() or idx.dtype == torch.bool):
        raise ValueError(f"{name} must be a 1-D integer tensor on U.device")
    out = idx.to(torch.int64)
    if out.numel() > 0 and (bool((out < 0).any()) or bool((out >= m).any()) or int(torch.unique(out).numel()) != int(out.numel())):
        raise ValueError(f"{name} must contain distinct indices in [0, m)")
    return out


def _swap_block_bracket(V: torch.Tensor, X: torch.Tensor, rho: torch.Tensor, inv_s2: float) -> tuple[float, float]:
    if V.shape[1] == 0:
        return 0.0, 0.0
    g_hat = 0.5 * (V.T @ X + X.T @ V)
    vn = V.norm(dim=0)
    eta = inv_s2 * float(torch.maximum(vn[:, None] * rho[None, :], rho[:, None] * vn[None, :]).norm())
    ev = torch.linalg.eigvalsh(torch.eye(V.shape[1], dtype=V.dtype, device=V.device) + inv_s2 * g_hat)
    return float(torch.log(ev.sub(eta).clamp_min(1.0)).sum()), float(torch.log(ev.add(eta).clamp_min(1.0)).sum())


def sensor_swap_bounds(U: torch.Tensor, weights: torch.Tensor, remove: torch.Tensor, add: torch.Tensor, *,
                       sigma: float = 1.0, cg_tol: float = 1e-8, cg_max_iter: int = 1000) -> dict[str, float | int]:
    """Positive-split capacitance bracket for a swap log-det difference Psi(w') - Psi(w) (§338; float64 bracket, not an interval certificate)."""
    inv_s2 = _validate_U_w(U, weights, sigma)
    m = U.shape[1]
    rem = _validate_swap_indices(remove, m, U.device, "remove")
    add_i = _validate_swap_indices(add, m, U.device, "add")
    if rem.numel() > 0 and add_i.numel() > 0 and bool(torch.isin(rem, add_i).any()):
        raise ValueError("remove and add must be disjoint")
    if (rem.numel() > 0 and bool((weights[rem] <= 0.0).any())) or (add_i.numel() > 0 and bool((weights[add_i] != 0.0).any())):
        raise ValueError("require weights[remove] > 0 and weights[add] == 0")
    if (isinstance(cg_tol, bool) or not isinstance(cg_tol, (int, float)) or not _finite(float(cg_tol))
            or cg_tol <= 0.0 or type(cg_max_iter) is not int or cg_max_iter < 1):
        raise ValueError("require finite cg_tol > 0 and int cg_max_iter >= 1")
    r_in, r_out = int(add_i.numel()), int(rem.numel())
    if r_in == 0 and r_out == 0:
        return {"lower": 0.0, "upper": 0.0, "matvecs": 0, "cg_iterations": 0, "max_residual": 0.0}
    w_minus = weights.clone()
    if r_out > 0:
        w_minus[rem] = 0.0
    w_col = w_minus.unsqueeze(1)
    V_in = U[:, add_i]
    V_out = U[:, rem] * weights[rem].sqrt().unsqueeze(0)
    V = torch.cat((V_in, V_out), dim=1)
    X, R = torch.zeros_like(V), V.clone()
    P, rr = R.clone(), R.square().sum(dim=0)
    tol_f = float(cg_tol)
    active, cg_iters = rr.sqrt() > tol_f, 0
    for it in range(cg_max_iter):
        if not bool(active.any()):
            break
        AP = P + inv_s2 * (U @ (w_col * (U.T @ P)))
        pAp = (P * AP).sum(dim=0)
        alpha = torch.where(active & (pAp > 0.0), rr / pAp.clamp_min(1e-300), 0.0)
        X, R = X + P * alpha.unsqueeze(0), R - AP * alpha.unsqueeze(0)
        rr_new = R.square().sum(dim=0)
        beta = torch.where(active & (rr > 0.0), rr_new / rr.clamp_min(1e-300), 0.0)
        rr, active = rr_new, rr_new.sqrt() > tol_f
        P = torch.where(active.unsqueeze(0), R + P * beta.unsqueeze(0), 0.0)
        cg_iters = it + 1
    AX = X + inv_s2 * (U @ (w_col * (U.T @ X)))
    rho = (V - AX).norm(dim=0)
    l_in, u_in = _swap_block_bracket(V_in, X[:, :r_in], rho[:r_in], inv_s2)
    l_out, u_out = _swap_block_bracket(V_out, X[:, r_in:], rho[r_in:], inv_s2)
    return {
        "lower": l_in - u_out,
        "upper": u_in - l_out,
        "matvecs": (cg_iters + 1) * V.shape[1],
        "cg_iterations": cg_iters,
        "max_residual": float(rho.max().item()),
    }


def _bracket_348(L_vv: torch.Tensor, L_vw: torch.Tensor, L_ww: torch.Tensor,
                 U_vv: torch.Tensor, U_vw: torch.Tensor, U_ww: torch.Tensor,
                 EtE: torch.Tensor) -> tuple[float, float, float]:
    s, r = U_vv.shape[0], U_ww.shape[0]
    I_s = torch.eye(s, dtype=U_vv.dtype, device=U_vv.device)
    I_r = torch.eye(r, dtype=U_ww.dtype, device=U_ww.device)
    b = 1.0 - float(torch.linalg.eigvalsh(U_ww)[-1])
    if b <= 0.0:
        return float("-inf"), float("inf"), b
    FU = U_vv + U_vw @ torch.linalg.solve(I_r - U_ww, U_vw.T)
    FU = 0.5 * (FU + FU.T)
    FL = L_vv + L_vw @ torch.linalg.solve(I_r - L_ww, L_vw.T)
    FL = 0.5 * (FL + FL.T)
    ev_fu = torch.linalg.eigvalsh(FU)
    u = float(torch.log((1.0 + ev_fu).clamp_min(1e-300)).sum())
    ev_fl1 = torch.linalg.eigvalsh(I_s + FL)
    l1 = float(torch.log(ev_fl1).sum()) if float(ev_fl1[0]) > 0.0 else 0.0
    e, B = float(torch.trace(EtE)), float(torch.linalg.svdvals(U_vw)[0])
    a = e * (1.0 + ((B + e) ** 2) / (b * b))
    l2 = float(torch.log(1.0 + (ev_fu - a).clamp_min(0.0)).sum())
    q, l3 = e * (1.0 + 1.0 / b), float("-inf")
    if q < 1.0:
        J_U = torch.cat((I_s, torch.linalg.solve(I_r - U_ww, U_vw.T)), dim=0)
        D = J_U.T @ EtE @ J_U
        D = 0.5 * (D + D.T)
        ev_m, V_m = torch.linalg.eigh(I_s + FU)
        inv_s = (V_m * ev_m.clamp_min(1e-300).rsqrt().unsqueeze(0)) @ V_m.T
        S_mat = I_s - inv_s @ D @ inv_s
        ev_s = torch.linalg.eigvalsh(0.5 * (S_mat + S_mat.T))
        if float(ev_s[0]) > 0.0:
            l3 = u + float(torch.log(ev_s).sum())
    return max(l1, l2, l3), u, b


def sensor_swap_bounds_batch(
    U: torch.Tensor, weights: torch.Tensor, remove: torch.Tensor, add: torch.Tensor, *,
    sigma: float = 1.0, cg_tol: float = 1e-8, cg_max_iter: int = 1000,
    precond_rank: int = 0, generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor | float | int]:
    """Shared-base Woodbury brackets for a batch of swaps from one block (P)CG solve (§348; float64 bounds, not interval certificates)."""
    inv_s2 = _validate_U_w(U, weights, sigma)
    m = U.shape[1]
    if (not isinstance(remove, torch.Tensor) or remove.ndim != 2 or remove.device != U.device
            or remove.is_floating_point() or remove.is_complex() or remove.dtype == torch.bool
            or not isinstance(add, torch.Tensor) or add.ndim != 2 or add.device != U.device
            or add.is_floating_point() or add.is_complex() or add.dtype == torch.bool
            or remove.shape[0] < 1 or remove.shape[1] < 1 or add.shape[1] < 1 or remove.shape[0] != add.shape[0]):
        raise ValueError("remove and add must be 2-D integer tensors on U.device with N >= 1, r_out >= 1, r_in >= 1")
    if (isinstance(cg_tol, bool) or not isinstance(cg_tol, (int, float)) or not _finite(float(cg_tol))
            or cg_tol <= 0.0 or type(cg_max_iter) is not int or cg_max_iter < 1
            or type(precond_rank) is not int or precond_rank < 0 or precond_rank > U.shape[0]
            or (generator is not None and not isinstance(generator, torch.Generator))):
        raise ValueError("require finite cg_tol > 0, int cg_max_iter >= 1, int precond_rank in [0, n], and generator None or torch.Generator")
    rem_i, add_i = remove.to(torch.int64), add.to(torch.int64)
    N = rem_i.shape[0]
    for j in range(N):
        rj = _validate_swap_indices(rem_i[j], m, U.device, "remove")
        aj = _validate_swap_indices(add_i[j], m, U.device, "add")
        if bool(torch.isin(rj, aj).any()):
            raise ValueError("remove and add must be disjoint")
        if bool((weights[rj] <= 0.0).any()) or bool((weights[aj] != 0.0).any()):
            raise ValueError("require weights[remove] > 0 and weights[add] == 0")
    D_all, R_all = torch.unique(add_i), torch.unique(rem_i)
    n_d, p = int(D_all.numel()), int(D_all.numel() + R_all.numel())
    scale = inv_s2 ** 0.5
    Z = torch.cat((U[:, D_all] * scale, U[:, R_all] * (weights[R_all].sqrt() * scale).unsqueeze(0)), dim=1)
    w_col = weights.unsqueeze(1)
    tol_vec = float(cg_tol) * Z.norm(dim=0)
    precond = None if precond_rank == 0 else _nystrom_precond(U, w_col, inv_s2, precond_rank, generator)
    X, cg_iters = _block_pcg(U, w_col, inv_s2, Z, tol_vec, cg_max_iter, precond)
    AX = X + inv_s2 * (U @ (w_col * (U.T @ X)))
    E = Z - AX
    max_res = float(E.norm(dim=0).max().item())
    ZtX = Z.T @ X
    C = ZtX + ZtX.T - X.T @ AX
    C = 0.5 * (C + C.T)
    EtE = E.T @ E
    EtE = 0.5 * (EtE + EtE.T)
    U_all = C + EtE
    lower = U.new_full((N,), float("-inf"))
    upper = U.new_full((N,), float("inf"))
    certified = torch.zeros(N, dtype=torch.bool, device=U.device)
    for j in range(N):
        ii = torch.searchsorted(D_all, add_i[j])
        io = n_d + torch.searchsorted(R_all, rem_i[j])
        ib = torch.cat((ii, io))
        l_in, u_in, b_in = _bracket_348(
            C[ii][:, ii], C[ii][:, io], C[io][:, io],
            U_all[ii][:, ii], U_all[ii][:, io], U_all[io][:, io], EtE[ib][:, ib],
        )
        Ew = EtE[io][:, io]
        EtE_out = torch.cat((torch.cat((Ew, Ew), dim=1), torch.cat((Ew, Ew), dim=1)), dim=0)
        l_out, u_out, b_out = _bracket_348(
            C[io][:, io], C[io][:, io], C[io][:, io],
            U_all[io][:, io], U_all[io][:, io], U_all[io][:, io], EtE_out,
        )
        if b_in > 0.0 and b_out > 0.0:
            lower[j], upper[j], certified[j] = l_in - u_out, u_in - l_out, True
    return {
        "lower": lower,
        "upper": upper,
        "certified": certified,
        "cg_iterations": cg_iters,
        "matvecs": p * (cg_iters + 1) + (precond_rank if precond is not None else 0),
        "columns": p,
        "max_residual": max_res,
    }


def sensor_swap_search(
    U: torch.Tensor,
    weights: torch.Tensor,
    propose: Callable[[torch.Tensor, int], tuple[torch.Tensor, torch.Tensor]],
    *,
    max_steps: int,
    sigma: float = 1.0,
    cg_tol: float = 1e-8,
    cg_max_iter: int = 1000,
    precond_rank: int = 0,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor | list[tuple[torch.Tensor, torch.Tensor]] | float | int | str]:
    """Fixed-cardinality certified swap local search via sensor_swap_bounds_batch (§348; float64 bounds, not interval certificates).

    Preserves the initial selection budget k = 1^T w at every accepted step and guarantees
    Psi(final) - Psi(initial) >= gain_lower by telescoping. No local- or global-optimum claim
    is made beyond the proposed neighbourhoods. Use cg_tol <= 1e-8 for search (#2613: 1e-4 lost
    5.3% on L2; empirical rule, not a quality certificate). Measured SP speedups (#2607/#2613)
    use exact-rank Nystrom (precond_rank = rank); with default precond_rank = 0, #2613 L2 T=8
    used 73 100 / 244 830 matvecs vs 4 524 / 11 568 for SP (16.2x / 21.2x).
    """
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("max_steps must be an int >= 1")
    if not isinstance(weights, torch.Tensor) or bool(((weights != 0.0) & (weights != 1.0)).any()):
        raise ValueError("weights must be a 0/1 tensor")
    w = weights.clone()
    accepted: list[tuple[torch.Tensor, torch.Tensor]] = []
    gains: list[float] = []
    matvecs = cert_count = eval_count = steps = 0
    stop_reason = "max_steps"
    for t in range(max_steps):
        steps += 1
        remove, add = propose(w.clone(), t)
        res = sensor_swap_bounds_batch(
            U, w, remove, add, sigma=sigma, cg_tol=cg_tol,
            cg_max_iter=cg_max_iter, precond_rank=precond_rank, generator=generator,
        )
        if remove.shape[1] != add.shape[1]:
            raise ValueError("remove and add must have equal width to preserve the selection budget")
        lower, upper, certified = res["lower"], res["upper"], res["certified"]
        matvecs += int(res["matvecs"])
        cert_count += int(certified.sum().item())
        eval_count += int(certified.numel())
        lo_eff = torch.where(certified, lower, lower.new_full((), float("-inf")))
        j = int(lo_eff.argmax().item())
        if float(lo_eff[j].item()) > 0.0:
            rj, aj = remove[j].to(torch.int64).clone(), add[j].to(torch.int64).clone()
            w[rj] = 0.0
            w[aj] = 1.0
            accepted.append((rj, aj))
            gains.append(float(lo_eff[j].item()))
        else:
            all_bad = bool(certified.all().item() and (upper <= 0.0).all().item())
            stop_reason = "no_improving_candidate" if all_bad else "no_certified_improvement"
            break
    return {
        "weights": w, "accepted": accepted,
        "lower_gains": torch.tensor(gains, dtype=torch.float64, device=U.device),
        "gain_lower": float(sum(gains)), "steps": steps, "stop_reason": stop_reason,
        "matvecs": matvecs, "certified_frac": cert_count / eval_count,
    }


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


def _a_eval_w(K: torch.Tensor, K2: torch.Tensor, trace_gamma: float, t: float, w: torch.Tensor, *, need_phi: bool = True) -> tuple[float, torch.Tensor]:
    m, dev = K.shape[0], K.device
    v = torch.sqrt(w.clamp_min(0.0))
    eye = torch.eye(m, dtype=torch.float64, device=dev)
    chol = torch.linalg.cholesky(eye + t * (v[:, None] * K * v[None, :]))
    phi = trace_gamma - t * float(torch.diagonal(torch.cholesky_solve(v[:, None] * K2 * v[None, :], chol)).sum()) if need_phi else 0.0
    b_mat = eye - t * (v[:, None] * torch.cholesky_solve(v[:, None] * K, chol))
    return phi, (b_mat * (K2 @ b_mat)).sum(dim=0)


def _a_subset_phi(K: torch.Tensor, K2: torch.Tensor, trace_gamma: float, t: float, S: torch.Tensor) -> float:
    chol = torch.linalg.cholesky(torch.eye(int(S.numel()), dtype=torch.float64, device=K.device) + t * K[S][:, S])
    return trace_gamma - t * float(torch.diagonal(torch.cholesky_solve(K2[S][:, S], chol)).sum())


def _a_binary_state(K: torch.Tensor, K2: torch.Tensor, trace_gamma: float, t: float, S: torch.Tensor) -> tuple[float, torch.Tensor, torch.Tensor]:
    k, dev = int(S.numel()), K.device
    chol = torch.linalg.cholesky(torch.eye(k, dtype=torch.float64, device=dev) + t * K[S][:, S])
    phi = trace_gamma - t * float(torch.diagonal(torch.cholesky_solve(K2[S][:, S], chol)).sum())
    x_mat = torch.cholesky_solve(K[S], chol)
    p_mat = K - t * (K[S].T @ x_mat)
    y_mat = K2 - t * (K2[S].T @ x_mat)
    c_mat = y_mat - t * (x_mat.T @ y_mat[S])
    return phi, 0.5 * (p_mat + p_mat.T), 0.5 * (c_mat + c_mat.T)


def _a_swap_values(P: torch.Tensor, C: torch.Tensor, phi: float, S: torch.Tensor, comp: torch.Tensor, t: float) -> torch.Tensor:
    q_j = -t / (1.0 - t * P[S, S])
    p_ij, c_ij = P[S][:, comp], C[S][:, comp]
    c_jj = C[S, S]
    p_new = P[comp, comp][None, :] - q_j[:, None] * p_ij.square()
    c_new = C[comp, comp][None, :] - 2.0 * q_j[:, None] * p_ij * c_ij + (q_j * q_j * c_jj)[:, None] * p_ij.square()
    return phi - (q_j * c_jj)[:, None] - t * c_new / (1.0 + t * p_new)


def sensor_a_placement(
    K: torch.Tensor, K2: torch.Tensor, trace_gamma: float, k: int, *,
    sigma: float = 1.0, tol: float = 1e-8, max_iter: int = 2000, max_swaps: int = 1000,
) -> dict[str, torch.Tensor | float | int | str]:
    """A-optimal sensor placement: relaxed weights + greedy/top-k + 1-swap rounding (§214, §209 (a)).

    Float64 bounds, not interval certificates.
    """
    if (
        not isinstance(K, torch.Tensor) or not isinstance(K2, torch.Tensor)
        or K.ndim != 2 or K.shape[0] != K.shape[1] or K.shape[0] < 1 or K2.shape != K.shape
        or K.dtype != torch.float64 or K2.dtype != torch.float64
        or not bool(torch.isfinite(K).all()) or not bool(torch.isfinite(K2).all())
        or not torch.allclose(K, K.T, rtol=1e-12, atol=1e-12)
        or not torch.allclose(K2, K2.T, rtol=1e-12, atol=1e-12)
    ):
        raise ValueError("K and K2 must be finite symmetric float64 (m, m) matrices of equal shape")
    m, dev = K.shape[0], K.device
    if (
        isinstance(trace_gamma, bool) or not isinstance(trace_gamma, (int, float))
        or not _finite(float(trace_gamma)) or trace_gamma <= 0.0
        or type(k) is not int or k < 1 or k > m
        or isinstance(sigma, bool) or not isinstance(sigma, (int, float))
        or not _finite(float(sigma)) or sigma <= 0.0
        or isinstance(tol, bool) or not isinstance(tol, (int, float)) or tol < 0.0
        or type(max_iter) is not int or max_iter < 0 or type(max_swaps) is not int or max_swaps < 0
    ):
        raise ValueError("invalid trace_gamma, k, sigma, tol, max_iter, or max_swaps")

    Ks, K2s = 0.5 * (K + K.T), 0.5 * (K2 + K2.T)
    t, tg = 1.0 / (float(sigma) * float(sigma)), float(trace_gamma)
    w = torch.full((m,), k / m, dtype=torch.float64, device=dev)
    val, c = _a_eval_w(Ks, K2s, tg, t, w)
    top_idx = torch.topk(c, k).indices
    gap = t * float(c[top_idx].sum() - torch.dot(w, c))
    iters, reason = 0, "certified" if gap <= tol * max(1.0, val) else "max_iter"
    for it in range(1, max_iter + 1):
        if gap <= tol * max(1.0, val):
            reason = "certified"
            break
        s_vec = torch.zeros_like(w)
        s_vec[top_idx] = 1.0
        d_vec = s_vec - w
        _, c1 = _a_eval_w(Ks, K2s, tg, t, s_vec, need_phi=False)
        if -t * float(torch.dot(d_vec, c1)) <= 0.0:
            gam = 1.0
        else:
            lo, hi = 0.0, 1.0
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                _, cm = _a_eval_w(Ks, K2s, tg, t, w + mid * d_vec, need_phi=False)
                if -t * float(torch.dot(d_vec, cm)) <= 0.0:
                    lo = mid
                else:
                    hi = mid
            gam = 0.5 * (lo + hi)
        w = (w + gam * d_vec).clamp(0.0, 1.0)
        val, c = _a_eval_w(Ks, K2s, tg, t, w)
        top_idx = torch.topk(c, k).indices
        gap = t * float(c[top_idx].sum() - torch.dot(w, c))
        iters = it
        if gap <= tol * max(1.0, val):
            reason = "certified"
            break

    P, C = Ks.clone(), K2s.clone()
    used = torch.zeros(m, dtype=torch.bool, device=dev)
    neg_inf = Ks.new_full((), float("-inf"))
    g_list: list[int] = []
    for _ in range(k):
        dec = (t / (1.0 + t * torch.diagonal(P))) * torch.diagonal(C)
        idx_i = int(torch.where(used, neg_inf, dec).argmax())
        q = float(t / (1.0 + t * P[idx_i, idx_i]))
        p_col, c_col, c_ii = P[:, idx_i].clone(), C[:, idx_i].clone(), float(C[idx_i, idx_i])
        P = P - q * torch.outer(p_col, p_col)
        C = C - q * (torch.outer(p_col, c_col) + torch.outer(c_col, p_col)) + (q * q * c_ii) * torch.outer(p_col, p_col)
        used[idx_i] = True
        g_list.append(idx_i)
    g_sub = torch.tensor(g_list, dtype=torch.int64, device=dev)
    greedy_val, Pg, Cg = _a_binary_state(Ks, K2s, tg, t, g_sub)
    tk_sub = torch.sort(-w, stable=True).indices[:k]
    topk_val, Pt, Ct = _a_binary_state(Ks, K2s, tg, t, tk_sub)
    if topk_val < greedy_val:
        S, start, bin_val, P, C = tk_sub.clone(), "topk", topk_val, Pt, Ct
    else:
        S, start, bin_val, P, C = g_sub.clone(), "greedy", greedy_val, Pg, Cg

    swaps = 0
    if k < m:
        in_s = torch.zeros(m, dtype=torch.bool, device=dev)
        in_s[S] = True
        for _ in range(max_swaps):
            comp = (~in_s).nonzero(as_tuple=False).flatten()
            cand = _a_swap_values(P, C, bin_val, S, comp, t)
            denom = 1.0 - t * P[S, S]
            bad = (~torch.isfinite(denom)) | (denom <= max(1e-3, 1e-12 * t * float(torch.diagonal(Ks).max())))
            if bool(bad.any()):
                for ii_b in bad.nonzero(as_tuple=False).flatten().tolist():
                    for jj_b in range(m - k):
                        s_cand = S.clone()
                        s_cand[ii_b] = comp[jj_b]
                        cand[ii_b, jj_b] = _a_subset_phi(Ks, K2s, tg, t, s_cand)
            ii, jj = divmod(int(cand.argmin()), m - k)
            s_try = S.clone()
            s_try[ii] = comp[jj]
            val_try, P_try, C_try = _a_binary_state(Ks, K2s, tg, t, s_try)
            if bin_val - val_try <= 1e-12 * max(1.0, bin_val):
                break
            in_s[int(S[ii])], in_s[int(comp[jj])] = False, True
            S, bin_val, P, C, swaps = s_try, val_try, P_try, C_try, swaps + 1

    subset = torch.sort(S).values
    bin_val, _, _ = _a_binary_state(Ks, K2s, tg, t, subset)
    lower = val - gap
    loss_bound = bin_val - lower
    gamma_sr = 1.0 / (1.0 + t * float(torch.diagonal(Ks).max()))
    greedy_bound = ((1.0 - gamma_sr / k) ** k) * (tg - lower) if start == "greedy" else float("inf")
    return {
        "weights": w, "value": val, "gap": gap, "lower": lower, "iterations": iters, "reason": reason,
        "subset": subset, "binary_value": bin_val, "greedy_value": greedy_val, "topk_value": topk_val,
        "start": start, "swaps": swaps, "loss_bound": loss_bound, "greedy_bound": greedy_bound,
        "loss": min(loss_bound, greedy_bound),
    }
