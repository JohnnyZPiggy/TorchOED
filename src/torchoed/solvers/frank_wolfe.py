"""Pairwise and away-step Frank-Wolfe approximate designs."""
import torch

from ..criteria import a_optimality, d_optimality, i_optimality
from ..operators.information import _gram_float32, _sensitivities_f32_apriori
from ..operators.low_rank import _ai_away_update, _ai_rank_update, _d_away_update


def _exact_step(criterion: str, d: float, h: float, C: float, p: int, lo: float, hi: float) -> float:
    if d <= 1:
        return lo
    if criterion == "D":
        t = (d-p)/(p*(d-1))
    else:
        V, U = h/d, max(0., C-h/d)
        if V == 0:
            return lo
        if U == 0:
            return hi
        R = (U/(V*(d-1)))**0.5
        t = (1-R)/(1+R*(d-1))
    return min(hi, max(lo, t))


def _init_fw_weights(F, initial_weights):
    p = F.shape[1]
    if initial_weights is None:
        R = F.clone()
        w = F.new_zeros(F.shape[0])
        initial = R.square().sum(1).max()
        for _ in range(p):
            norms = R.square().sum(1)
            i = norms.argmax()
            if bool(norms[i] <= 1e-12 * initial):
                raise ValueError("F is numerically rank deficient")
            q = R[i] / norms[i].sqrt()
            R = R - (R @ q)[:, None] * q
            w[i] = 1 / p
        return w
    if (not isinstance(initial_weights, torch.Tensor) or initial_weights.dtype != F.dtype
            or initial_weights.device != F.device or initial_weights.shape != (len(F),)
            or not bool(torch.isfinite(initial_weights).all())
            or bool((initial_weights < 0).any()) or abs(float(initial_weights.sum()) - 1) > 1e-12):
        raise ValueError("initial_weights must match F and be finite nonnegative float64 (m,) summing to 1")
    w = initial_weights.clone()
    if abs(float(w.sum()) - 1.0) > 16 * torch.finfo(F.dtype).eps:
        w /= w.sum()
    return w


def _away_float32(F, tol, max_iter, initial_weights):
    """Away-step D float32 search (§246, §253), float64 finish and certificate."""
    p = F.shape[1]
    F32 = F.float()
    w = _init_fw_weights(F, initial_weights)
    target = 1.0 - max(tol, 1e-6)
    best_eff = -float("inf")
    stall = 0
    used = 0
    while used < max_iter:
        M_hat, _ = _gram_float32(F32, w, chunk=4096)
        try:
            sens = _sensitivities_f32_apriori(F32, M_hat)
        except torch.linalg.LinAlgError:
            break
        eff = float(sens["efficiency_lower"])
        if eff >= best_eff + 1e-12:
            best_eff = eff
            stall = 0
        else:
            stall += 1
        if eff >= target or stall >= 20:
            break
        d = sens["d"]
        support = (w > 0).nonzero().flatten()
        a, b = torch.stack((d.argmax(), support[d[support].argmin()])).tolist()
        away = len(support) > 1 and bool(p - d[b] > d[a] - p)
        k = b if away else a
        lo = -float(w[k] / (1.0 - w[k])) if away else 0.0
        hi = 0.0 if away else 1.0
        t = _exact_step("D", float(d[k]), float(d[k]), float(p), p, lo, hi)
        w *= 1.0 - t
        w[k] += t
        if away and t == lo:
            w[k] = 0.0
        used += 1
    return w / w.sum(), used


_LAZY_MIN_M = 10_000
_F64_U = 2.0**-53


def _isfinite(x: float) -> bool:
    return x == x and abs(x) != float("inf")


def _gamma(j: int) -> float:
    return (j * _F64_U) / (1.0 - j * _F64_U) if j * _F64_U < 1.0 else float("inf")


def _lazy_eps_a(N: torch.Tensor, Lc: torch.Tensor) -> float:
    p = N.shape[0]
    B = torch.cholesky_inverse(Lc)
    e = float(torch.linalg.matrix_norm(torch.eye(p, dtype=N.dtype, device=N.device) - B @ N, ord="fro"))
    if not _isfinite(e) or e >= 1.0:
        return float("inf")
    H = float(torch.linalg.matrix_norm(B, ord="fro")) / (1.0 - e)
    K = H * float(torch.linalg.matrix_norm(N, ord="fro"))
    g = _gamma(p + 1)
    if p * g >= 1.0:
        return float("inf")
    d = K * (g * (3.0 + g) * p / (1.0 - p * g))
    if not _isfinite(d) or d >= 1.0:
        return float("inf")
    gp = _gamma(p)
    return max((1.0 + gp) / ((1.0 - d) ** 2) - 1.0, 1.0 - (1.0 - gp) / ((1.0 + d) ** 2))


def _svd_norm_upper(X: torch.Tensor) -> tuple[float, float]:
    """Certified spectral norm upper bound and s_max for square X (§321 (a)-(b))."""
    omega = 1e-12
    up = lambda x: x * (1.0 + omega)
    down = lambda x: x * (1.0 - omega)
    p = X.shape[0]
    U, s, Vh = torch.linalg.svd(X)
    s_max = float(s[0])
    if (
        not bool(torch.isfinite(U).all())
        or not bool(torch.isfinite(s).all())
        or not bool(torch.isfinite(Vh).all())
        or not _isfinite(s_max)
        or float(s.min()) < 0.0
    ):
        return float("inf"), s_max
    g = up(_gamma(p))
    if not _isfinite(g) or g >= 1.0:
        return float("inf"), s_max
    k = up(g / down(1.0 - g))
    inv_u = down(1.0 - _F64_U)

    def _env_fro(A: torch.Tensor, B: torch.Tensor, C: torch.Tensor, D: torch.Tensor) -> float:
        R = A @ B - C @ D
        W = up(up(R.abs() / inv_u) + up(k * up(A.abs() @ B.abs() + C.abs() @ D.abs())))
        return up(float(torch.linalg.matrix_norm(W, ord="fro")))

    V = Vh.mT
    Z = torch.diag(s)
    I = torch.eye(p, dtype=X.dtype, device=X.device)
    e = _env_fro(X, V, U, Z)
    f = _env_fro(V.mT, V, I, I)
    h = _env_fro(U.mT, U, I, I)
    if not (_isfinite(e) and _isfinite(f) and _isfinite(h)) or f >= 1.0:
        return float("inf"), s_max
    s_svd = up(up(up(s_max * up(up(1.0 + h) ** 0.5)) + e) / down(down(1.0 - f) ** 0.5))
    return (s_svd if _isfinite(s_svd) else float("inf")), s_max


def _lazy_eps_rho(N: torch.Tensor, M_prev: torch.Tensor, X: torch.Tensor, H: float) -> tuple[float, float]:
    gp = _gamma(N.shape[0])
    r = (M_prev - N @ X).abs() / (1.0 - _F64_U) + gp * (N.abs() @ X.abs())
    e_t = H * float(torch.linalg.matrix_norm(r, ord="fro"))
    s1 = float(torch.linalg.matrix_norm(X, ord=1))
    sinf = float(torch.linalg.matrix_norm(X, ord=float("inf")))
    sfro = float(torch.linalg.matrix_norm(X, ord="fro"))
    s_svd, s_max = _svd_norm_upper(X)
    S = min(s_svd, min((s1 * sinf) ** 0.5, sfro))
    rho_hat = s_max * s_max
    if not _isfinite(rho_hat) or rho_hat <= 0.0:
        return float("inf"), rho_hat
    return max(0.0, ((S + e_t) ** 2) / rho_hat - 1.0), rho_hat


def _rho_a(M_prev: torch.Tensor, M: torch.Tensor) -> float:
    return float(torch.linalg.svdvals(torch.linalg.solve(M, M_prev))[0].square())


def _rho_i(
    M_prev: torch.Tensor,
    M: torch.Tensor,
    f_j: torch.Tensor,
    f_l: torch.Tensor,
    alpha: float,
    C: torch.Tensor,
) -> float:
    if alpha == 0.0:
        return 1.0
    U = torch.stack((f_j, f_l), dim=1)
    UH = U * U.new_tensor((alpha, -alpha))
    P = C.mT @ torch.linalg.solve(M, UH)
    Q = torch.linalg.solve_triangular(C, U, upper=False)
    Z, _ = torch.linalg.qr(torch.cat((P, Q), dim=1), mode="reduced")
    r = Z.shape[1]
    K = torch.eye(r, dtype=M.dtype, device=M.device) - (Z.mT @ P) @ (Z.mT @ Q).mT
    val = float(torch.linalg.svdvals(K)[0].square())
    return max(1.0, val) if r < M.shape[0] else val


def _i_bounds(
    F_sub: torch.Tensor, M: torch.Tensor, L: torch.Tensor, C: torch.Tensor, V: torch.Tensor,
    J: float, c_fro: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    gp = _gamma(M.shape[0])
    W = torch.linalg.solve_triangular(L.mT, F_sub, upper=True, left=False)
    s = (W @ V).square().sum(1)
    Z = torch.linalg.solve_triangular(L.mT, torch.linalg.solve_triangular(L, F_sub.mT, upper=False), upper=True)
    y_norm = (C.mT @ Z).norm(dim=0)
    r = ((F_sub.mT - M @ Z).abs() / (1.0 - _F64_U) + gp * (M.abs() @ Z.abs())).norm(dim=0)
    e = gp * (C.abs().mT @ Z.abs()).norm(dim=0)
    eta = e + c_fro * J * r
    lo = (y_norm - eta).clamp_min(0.0).square() * (1.0 - 1e-12)
    hi = (y_norm + eta).square() * (1.0 + 1e-12)
    ok = (
        _isfinite(J) and bool(torch.isfinite(lo).all()) and bool(torch.isfinite(hi).all())
        and bool((J * r < 1.0).all())
    )
    return s, lo, hi, ok


def _lazy_i_scan(F, L, C, V, support, keys, R_scale, M_prev, M, step_info):
    p = M.shape[0]
    B_inv = torch.cholesky_inverse(L)
    e = float(torch.linalg.matrix_norm(torch.eye(p, dtype=M.dtype, device=M.device) - B_inv @ M, ord="fro"))
    J = float(torch.linalg.matrix_norm(B_inv, ord="fro")) / (1.0 - e) if _isfinite(e) and e < 1.0 else float("inf")
    c_fro = float(torch.linalg.matrix_norm(C, ord="fro"))

    def full_eval():
        s, _, hi, _ = _i_bounds(F, M, L, C, V, J, c_fro)
        a = int(s.argmax())
        b = int(support[s[support].argmin()])
        return a, b, float(s[a]), float(s[b]), hi.clone(), 1.0, True, F.shape[0]

    if keys is None or step_info is None:
        return full_eval()
    if len(step_info) == 6:
        _, _, alpha, B_mat, b_val, l_val = step_info
        if alpha == 0.0:
            rho = 1.0
        else:
            from ..certificates.robust import _certified_rho_i
            rho = _certified_rho_i(M_prev, M, B_mat, b_val, l_val)
    else:
        f_j, f_l, alpha = step_info
        rho = _rho_i(M_prev, M, f_j, f_l, alpha, C) * (1.0 + 1e-9)
    R_scale *= rho
    if not _isfinite(J) or not _isfinite(R_scale) or R_scale > 2.0:
        return full_eval()
    idx0 = torch.unique(torch.cat((support, keys.argmax().unsqueeze(0))))
    _, lo0, _, ok0 = _i_bounds(F[idx0], M, L, C, V, J, c_fro)
    if not ok0:
        return full_eval()
    best = lo0.max()
    idx = torch.nonzero(R_scale * keys >= best, as_tuple=False).flatten()
    if idx.numel() > F.shape[0] // 2:
        return full_eval()
    cand = torch.unique(torch.cat((idx, idx0)))
    sc, _, hic, okc = _i_bounds(F[cand], M, L, C, V, J, c_fro)
    if not okc:
        return full_eval()
    keys[cand] = hic / R_scale
    a_pos = int(sc.argmax())
    a = int(cand[a_pos])
    sup_pos = torch.searchsorted(cand, support)
    b_pos = int(sc[sup_pos].argmin())
    b = int(support[b_pos])
    return a, b, float(sc[a_pos]), float(sc[sup_pos[b_pos]]), keys, R_scale, False, int(cand.numel())


def _lazy_a_scan(F, L, V, support, keys, R_scale, M_prev, M, state=None):
    if state is None:
        state = {"P": 1.0, "n": 0}
    if keys is None:
        state["P"], state["n"] = 1.0, 0
        W = torch.linalg.solve_triangular(L.mT, F, upper=True, left=False)
        s = (W @ V).square().sum(1)
        a = int(s.argmax())
        b = int(support[s[support].argmin()])
        return a, b, float(s[a]), float(s[b]), s.clone(), 1.0, True, F.shape[0]
    p = M.shape[0]
    B = torch.cholesky_inverse(L)
    e = float(torch.linalg.matrix_norm(torch.eye(p, dtype=M.dtype, device=M.device) - B @ M, ord="fro"))
    H = float(torch.linalg.matrix_norm(B, ord="fro")) / (1.0 - e) if _isfinite(e) and e < 1.0 else float("inf")
    eps_a = _lazy_eps_a(M, L)
    X = torch.linalg.solve(M, M_prev)
    if _isfinite(H):
        eps_rho, rho_hat = _lazy_eps_rho(M, M_prev, X, H)
    else:
        rho_hat = float(torch.linalg.svdvals(X)[0].square())
        eps_rho = float("inf")
    R_scale *= rho_hat
    P = state["P"] * (1.0 + eps_rho)
    n = state["n"] + 1
    gn = _gamma(n)
    one_plus_eta = (
        P / ((1.0 - eps_a) * ((1.0 - _F64_U) ** 2) * (1.0 - gn))
        if _isfinite(eps_a) and eps_a < 1.0 and _isfinite(gn) and gn < 1.0
        else float("inf")
    )
    if not (_isfinite(eps_a) and _isfinite(eps_rho) and _isfinite(one_plus_eta) and one_plus_eta <= 2.0):
        state["P"], state["n"] = 1.0, 0
        W = torch.linalg.solve_triangular(L.mT, F, upper=True, left=False)
        s = (W @ V).square().sum(1)
        a = int(s.argmax())
        b = int(support[s[support].argmin()])
        return a, b, float(s[a]), float(s[b]), s.clone(), 1.0, True, F.shape[0]
    state["P"], state["n"] = P, n
    idx0 = torch.unique(torch.cat((support, keys.argmax().unsqueeze(0))))
    W0 = torch.linalg.solve_triangular(L.mT, F[idx0], upper=True, left=False)
    best = (W0 @ V).square().sum(1).max()
    thr = float(best) / ((1.0 + eps_a) * R_scale * one_plus_eta) * (1.0 - 8.0 * _F64_U)
    idx = torch.nonzero(keys >= thr, as_tuple=False).flatten()
    if idx.numel() > F.shape[0] // 2:
        state["P"], state["n"] = 1.0, 0
        W = torch.linalg.solve_triangular(L.mT, F, upper=True, left=False)
        s = (W @ V).square().sum(1)
        a = int(s.argmax())
        b = int(support[s[support].argmin()])
        return a, b, float(s[a]), float(s[b]), s.clone(), 1.0, True, F.shape[0]
    cand = torch.unique(torch.cat((idx, idx0)))
    Wc = torch.linalg.solve_triangular(L.mT, F[cand], upper=True, left=False)
    sc = (Wc @ V).square().sum(1)
    keys[cand] = sc / R_scale
    a_pos = int(sc.argmax())
    a = int(cand[a_pos])
    sup_pos = torch.searchsorted(cand, support)
    b_pos = int(sc[sup_pos].argmin())
    b = int(support[b_pos])
    return a, b, float(sc[a_pos]), float(sc[sup_pos[b_pos]]), keys, R_scale, False, int(cand.numel())


def _frank_wolfe_design(
    F, criterion, B, tol, max_iter, initial_weights, method, screen_every, p,
    screen_d, screen_kiefer, _d_rank_update,
):
    if criterion == "I":
        if (B is None or B.dtype != F.dtype or B.device != F.device
                or B.shape != (p, p) or not torch.allclose(B, B.mT)):
            raise ValueError("I requires symmetric float64 B matching F")
        C = torch.linalg.cholesky(B)
    else:
        if B is not None:
            raise ValueError("B is only used for I")
        C = torch.eye(p, dtype=F.dtype, device=F.device)
    w = _init_fw_weights(F, initial_weights)
    if initial_weights is not None:
        initial_weights = w.clone()
    iteration = 0
    H = None
    F_orig = F
    active = torch.arange(F.shape[0], device=F.device) if screen_every > 0 else None
    screen_gap = screen_every
    next_screen = screen_every
    rank_updates = criterion == "D"
    ai_away = criterion in ("A", "I") and method == "away"
    ai_updates = (criterion in ("A", "I") and F.device.type == "cuda" and method == "pairwise") or ai_away
    lazy_a = criterion in ("A", "I") and method == "pairwise" and not ai_updates and F.shape[0] >= _LAZY_MIN_M
    b_metric = None
    if lazy_a and criterion == "I":
        from ..certificates.robust import _certified_b_metric
        b_metric = _certified_b_metric(B)
        if b_metric is None:
            lazy_a = False
    keys, R_scale, M_prev, lazy_state, last_step = None, 1.0, None, {"P": 1.0, "n": 0}, None
    while True:
        support = (w > 0).nonzero().flatten()
        if iteration == 0:
            initial_support = support
        refresh = (not rank_updates and not ai_updates) or H is None or iteration % 50 == 0
        if lazy_a:
            X = F[support]
            M = X.mT @ (w[support, None] * X)
            L = torch.linalg.cholesky(M)
            V = torch.linalg.solve_triangular(L, C, upper=False)
            tau = V.square().sum()
            if criterion == "I":
                a, b, s_max, s_b, keys, R_scale, did_full, _ = _lazy_i_scan(
                    F, L, C, V, support, keys, R_scale, M_prev, M, last_step,
                )
            else:
                a, b, s_max, s_b, keys, R_scale, did_full, _ = _lazy_a_scan(
                    F, L, V, support, keys, R_scale, M_prev, M, lazy_state,
                )
            M_prev = M
            beta = float(tau) / s_max
        else:
            if refresh:
                X = F[support]
                M = X.mT @ (w[support, None] * X)
                L = torch.linalg.cholesky(M)
                W = torch.linalg.solve_triangular(L.mT, F, upper=True, left=False)
                d = W.square().sum(1)
                if rank_updates or ai_updates:
                    H = torch.cholesky_inverse(L)
            if criterion == "D":
                s, tau = d, F.new_tensor(p)
            elif not ai_updates or refresh:
                V = torch.linalg.solve_triangular(L, C, upper=False)
                Gt = W @ V
                s, tau = Gt.square().sum(1), V.square().sum()
                if ai_updates:
                    R = F @ H
            beta = float(tau / s.max())
        if rank_updates and beta < 1 - tol and iteration < max_iter:
            gap = 64 * torch.finfo(F.dtype).eps * s.abs().max()
            if (s >= s.max() - gap).sum() > 1:
                # Replay ambiguous problems from initialization with original arithmetic.
                rank_updates = False
                if active is not None:
                    F = F_orig
                    active = torch.arange(F_orig.shape[0], device=F_orig.device)
                    w = F_orig.new_zeros(F_orig.shape[0])
                    screen_gap = screen_every
                    next_screen = iteration + screen_every
                if initial_weights is None:
                    w.zero_()
                    w[initial_support] = 1 / p
                else:
                    w.copy_(initial_weights)
                H = None
                continue
        if (criterion == "D" or ai_away) and not refresh:
            # Resolve competing candidates using the original Cholesky arithmetic.
            gap = 64 * torch.finfo(F.dtype).eps * s.abs().max()
            if ((s >= s.max() - gap).sum() > 1 or
                    (s[support] <= s[support].min() + gap).sum() > 1):
                H = None
                continue
        if beta >= 1 - tol or iteration == max_iter:
            if lazy_a and not did_full:
                W = torch.linalg.solve_triangular(L.mT, F, upper=True, left=False)
                s_full = (W @ V).square().sum(1)
                beta = float(tau / s_full.max())
                if beta < 1 - tol and iteration < max_iter:
                    keys = s_full.clone() if criterion == "A" else None
                    R_scale = 1.0
                    lazy_state["P"], lazy_state["n"] = 1.0, 0
                    a = int(s_full.argmax())
                    b = int(support[s_full[support].argmin()])
                    s_max, s_b = float(s_full[a]), float(s_full[b])
                else:
                    value = a_optimality(M) if criterion == "A" else i_optimality(M, B)
                    if abs(float(w.sum()) - 1.0) > 16 * torch.finfo(F.dtype).eps:
                        w /= w.sum()
                    return dict(weights=w, value=value, efficiency_bound=beta, iterations=iteration)
            else:
                if not refresh:
                    # Only a fresh Cholesky evaluation may certify termination.
                    H = None
                    continue
                value = (d_optimality(M) if criterion == "D" else
                         a_optimality(M) if criterion == "A" else i_optimality(M, B))
                if active is not None:
                    w_full = F_orig.new_zeros(F_orig.shape[0])
                    w_full[active] = w
                    W_full = torch.linalg.solve_triangular(L.mT, F_orig, upper=True, left=False)
                    if criterion == "D":
                        eff_full = float(p / W_full.square().sum(1).max())
                    else:
                        V_full = torch.linalg.solve_triangular(L, C, upper=False)
                        eff_full = float(V_full.square().sum() / (W_full @ V_full).square().sum(1).max())
                    if abs(float(w_full.sum()) - 1.0) > 16 * torch.finfo(F.dtype).eps:
                        w_full /= w_full.sum()
                    return dict(weights=w_full, value=value, efficiency_bound=eff_full, iterations=iteration)
                if abs(float(w.sum()) - 1.0) > 16 * torch.finfo(F.dtype).eps:
                    w /= w.sum()
                return dict(weights=w, value=value, efficiency_bound=beta, iterations=iteration)
        if not lazy_a:
            a, b = torch.stack((s.argmax(), support[s[support].argmin()])).tolist()
        if method == "away":
            away = len(support) > 1 and bool(tau-s[b] > s[a]-tau)
            k = b if away else a
            lo = -float(w[k]/(1-w[k])) if away else 0.
            hi = 0. if away else 1.
            dk = float(F[k]@(H@F[k])) if ai_away else float(d[k])
            t = _exact_step(criterion, dk, float(s[k]), float(tau), p, lo, hi)
            if criterion != "D" and 1+(dk-1)*t <= 0:
                k, away = a, False
                dk = float(F[k]@(H@F[k])) if ai_away else float(d[k])
                t = _exact_step(criterion, dk, float(s[k]), float(tau), p, 0., 1.)
            w *= 1-t
            w[k] += t
            if away and t == lo:
                w[k] = 0.
            if abs(float(w.sum()) - 1.0) > 16 * torch.finfo(F.dtype).eps:
                w /= w.sum()
            if rank_updates:
                H, d = _d_away_update(F, H, d, k, t)
            elif ai_away:
                H, R, s, tau = _ai_away_update(F, C if criterion == "A" else B, (H, R, s, tau), k, t)
            iteration += 1
            if active is not None and iteration == next_screen:
                mask = screen_d(F, w) if criterion == "D" else screen_kiefer(F, w, q=-1.0)
                if bool(mask.any()):
                    keep = ~mask
                    active = active[keep]
                    F = F[keep]
                    w = w[keep]
                    w = w / w.sum()
                    H = None
                    screen_gap = screen_every
                else:
                    screen_gap *= 2
                next_screen = iteration + screen_gap
            continue
        if lazy_a:
            Wab = torch.linalg.solve_triangular(L.mT, F[[a, b]], upper=True, left=False)
            Gtab = Wab @ V
            da, db = Wab[0].square().sum(), Wab[1].square().sum()
            dab = Wab[0] @ Wab[1]
            sa, sb, gt_ab = F.new_tensor(s_max), F.new_tensor(s_b), Gtab[0] @ Gtab[1]
        elif ai_updates:
            da, db, dab = F[a] @ R[a], F[b] @ R[b], F[a] @ R[b]
            z = R[a] @ R[b] if criterion == "A" else R[a] @ (B @ R[b])
        else:
            da, db = d[a], d[b]
            dab = F[a] @ (H @ F[b]) if criterion == "D" and not refresh else W[a] @ W[b]
        e1, e2 = da - db, (da * db - dab.square()).clamp_min(0)
        if criterion == "D":
            root = float(e1 / (2 * e2)) if e2 > 0 else float("inf")
        else:
            sa_val = sa if lazy_a else s[a]
            sb_val = sb if lazy_a else s[b]
            q = sb_val - sa_val
            c2 = sa_val * db + sb_val * da - 2 * (gt_ab if lazy_a else (z if ai_updates else Gt[a] @ Gt[b])) * dab
            discriminant = c2.square() - (c2 * e1 + q * e2) * q
            denominator = c2 + discriminant.clamp_min(0).sqrt()
            root = float(-q / denominator) if discriminant >= 0 and denominator > 0 else float("inf")
        alpha = min(root, float(w[b]))
        if lazy_a and criterion == "I" and b_metric is not None:
            last_step = (F[a], F[b], alpha, B, b_metric[0], b_metric[1])
        w[a] += alpha
        w[b] -= alpha
        if rank_updates:
            H, d = _d_rank_update(F, H, d, a, b, alpha)
        elif ai_updates:
            H, R, s, tau = _ai_rank_update(F, C if criterion == "A" else B,
                                          (H, R, s, tau), a, b, alpha)
        iteration += 1
