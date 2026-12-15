"""Frequency-domain D- and L-/c-optimal input spectra for SISO output-error models (§211, §217)."""

import torch


def _oe_gamma(om: torch.Tensor, b: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    nb, nf, dev = b.shape[0], f.shape[0], b.device
    kb = torch.arange(1, nb + 1, dtype=torch.float64, device=dev)
    zb = torch.exp((-1j) * om[:, None] * kb[None, :])
    if nf > 0:
        b_val = zb @ b.to(torch.complex128)
        kf = torch.arange(1, nf + 1, dtype=torch.float64, device=dev)
        zf = torch.exp((-1j) * om[:, None] * kf[None, :])
        f_val = 1.0 + zf @ f.to(torch.complex128)
        return torch.cat([zb / f_val[:, None], -zf * (b_val / (f_val * f_val))[:, None]], dim=1)
    return zb


def _bisect_l_step(
    chol: torch.Tensor, rj: torch.Tensor, sj: torch.Tensor, L_mat: torch.Tensor
) -> float:
    u = torch.linalg.solve_triangular(chol, torch.stack([rj, sj], dim=1), upper=False)
    evals, evecs = torch.linalg.eigh(u @ u.T)
    z = evecs.T @ torch.linalg.solve_triangular(chol, L_mat, upper=False)
    lam, b2 = evals.tolist(), (z * z).sum(dim=1).tolist()

    def _dphi(g: float) -> float:
        return -sum(bk * (lk - 1.0) / ((1.0 - g + g * lk) ** 2) for bk, lk in zip(b2, lam))

    hi = 1.0 - 1e-12
    if _dphi(hi) <= 0.0:
        return hi
    lo = 0.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _dphi(mid) <= 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _validate_oe_model(b, f, sigma, n_grid):
    if (
        b.ndim != 1 or f.ndim != 1 or b.dtype != torch.float64 or f.dtype != torch.float64
        or b.shape[0] < 1 or not bool(torch.isfinite(b).all()) or not bool(torch.isfinite(f).all())
        or sigma <= 0.0 or n_grid < 1
    ):
        raise ValueError("invalid b, f, sigma, or n_grid")
    nb, nf, dev = b.shape[0], f.shape[0], b.device
    if nf > 0:
        comp = torch.zeros((nf, nf), dtype=torch.float64, device=dev)
        comp[0], comp[1:, :-1] = -f, torch.eye(nf - 1, dtype=torch.float64, device=dev)
        if float(torch.linalg.eigvals(comp).abs().max()) >= 1.0:
            raise ValueError("F polynomial must be stable (all roots |z| < 1)")


def _oe_l_matrix(b, f, L, omega_c):
    p = b.numel() + f.numel()
    if (L is None) == (omega_c is None):
        raise ValueError("criterion='L' requires exactly one of L or omega_c")
    if L is not None:
        if (
            L.ndim != 2 or L.dtype != torch.float64 or L.shape[0] != p or L.shape[1] < 1
            or not bool(torch.isfinite(L).all())
        ):
            raise ValueError("L must be finite float64 with shape (p, r), r >= 1")
        return L.to(device=b.device)
    assert omega_c is not None
    oc_t = torch.tensor([float(omega_c)], dtype=torch.float64, device=b.device)
    if not bool(torch.isfinite(oc_t).all()) or omega_c < 0.0 or omega_c > torch.pi:
        raise ValueError("omega_c must be finite in [0, pi]")
    gc = _oe_gamma(oc_t, b, f)[0]
    return gc.real[:, None] if omega_c in (0.0, torch.pi) else torch.stack([gc.real, gc.imag], dim=1)


def input_spectrum_design(
    b: torch.Tensor,
    f: torch.Tensor,
    *,
    omegas: torch.Tensor | None = None,
    n_grid: int = 256,
    sigma: float = 1.0,
    tol: float = 1e-6,
    max_iter: int = 100_000,
    criterion: str = "D",
    L: torch.Tensor | None = None,
    omega_c: float | None = None,
) -> dict[str, torch.Tensor | float | int]:
    """D-optimal (§211) or L-/c-optimal (§217) input spectrum for SISO OE model G = B/F.

    For ``criterion="L"`` (§217), runs unregularized Frank-Wolfe with exact line search
    and certifies the output via §217 (c); the iteration itself has no convergence proof.
    """
    if criterion not in ("D", "L"):
        raise ValueError(f"unknown criterion: {criterion!r}")
    _validate_oe_model(b, f, sigma, n_grid)
    nb, nf, dev = b.shape[0], f.shape[0], b.device
    p = nb + nf
    if omegas is None:
        om = torch.pi * (torch.arange(1, n_grid + 1, dtype=torch.float64, device=dev) - 0.5) / n_grid
    else:
        if (
            omegas.ndim != 1 or omegas.dtype != torch.float64 or omegas.shape[0] < 1
            or not bool(torch.isfinite(omegas).all())
            or bool(torch.any((omegas < 0.0) | (omegas > torch.pi)))
        ):
            raise ValueError("omegas must be 1-D finite float64 in [0, pi]")
        om = omegas.to(device=dev)

    L_mat = _oe_l_matrix(b, f, L, omega_c) if criterion == "L" else None

    m = om.shape[0]
    gamma = _oe_gamma(om, b, f)
    r, s = gamma.real / sigma, gamma.imag / sigma

    w = torch.full((m,), 1.0 / m, dtype=torch.float64, device=dev)
    iters = 0
    if criterion == "D":
        def _step_stats(w_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            info_ = (r * w_vec[:, None]).T @ r + (s * w_vec[:, None]).T @ s
            chol_ = torch.linalg.cholesky(info_)
            yr = torch.linalg.solve_triangular(chol_, r.T, upper=False)
            ys = torch.linalg.solve_triangular(chol_, s.T, upper=False)
            return info_, chol_, (yr * yr).sum(dim=0) + (ys * ys).sum(dim=0)

        info, chol, d = _step_stats(w)
        eff = p / float(d.max())
        while iters < max_iter and eff < 1.0 - tol:
            w = w * (d / p)
            w = w / w.sum()
            iters += 1
            info, chol, d = _step_stats(w)
            eff = p / float(d.max())
        val = 2.0 * float(torch.log(torch.diagonal(chol)).sum())
    else:
        assert L_mat is not None
        def _l_stats(w_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]:
            info_ = (r * w_vec[:, None]).T @ r + (s * w_vec[:, None]).T @ s
            chol_ = torch.linalg.cholesky(info_)
            y = torch.cholesky_solve(L_mat, chol_)
            f_val = float((L_mat * y).sum())
            ry, sy = r @ y, s @ y
            return info_, chol_, f_val, (ry * ry).sum(dim=1) + (sy * sy).sum(dim=1)

        info, chol, val, d = _l_stats(w)
        eff = val / float(d.max())
        while iters < max_iter and eff < 1.0 - tol:
            j = int(torch.argmax(d))
            step = _bisect_l_step(chol, r[j], s[j], L_mat)
            w = (1.0 - step) * w
            w[j] = w[j] + step
            iters += 1
            info, chol, val, d = _l_stats(w)
            eff = val / float(d.max())

    amps = torch.where((om > 0.0) & (om < torch.pi), torch.sqrt(2.0 * w), torch.sqrt(w))
    return {
        "weights": w, "omegas": om, "information": info, "value": val,
        "efficiency_bound": eff, "amplitudes": amps, "iterations": iters,
    }


def _continuum_max_d(b, f, A):
    p, nf = b.numel() + f.numel(), f.numel()
    angle = (torch.arange(p, dtype=b.dtype, device=b.device) + .5) * torch.pi / p
    c = angle.cos()
    z = torch.exp(-1j * angle)
    coefficients = torch.cat((b.new_ones(1), f))
    def evaluate(poly, x):
        return (x[..., None] ** torch.arange(len(poly), device=x.device)) @ poly

    F = evaluate(coefficients.to(z.dtype), z)
    H = _oe_gamma(angle, b, f) * F.square()[:, None]
    numerator = (H.conj() * (H @ A.to(H.dtype))).sum(dim=1).real
    N = torch.linalg.solve(c[:, None] ** torch.arange(p, device=b.device), numerator)
    D = b.new_zeros(nf + 1)
    T_prev, T_curr = D.clone(), D.clone()
    T_prev[0] = 1
    D[0] = coefficients.square().sum()
    if nf:
        T_curr[1] = 1
    for lag in range(1, nf + 1):
        D += 2 * torch.dot(coefficients[:-lag], coefficients[lag:]) * T_curr
        T_prev, T_curr = T_curr, 2 * torch.cat((D.new_zeros(1), T_curr[:-1])) - T_prev

    def derivative(q):
        return q[1:] * torch.arange(1, len(q), device=q.device)

    def product(a, q):
        return torch.nn.functional.conv1d(a[None, None], q.flip(0)[None, None], padding=len(q) - 1).flatten()

    S = product(derivative(N), D) - 2 * product(N, derivative(D)) if nf else derivative(N)
    while len(S) > 1 and bool(S[-1].abs() <= torch.finfo(S.dtype).eps * S.abs().max()):
        S = S[:-1]
    roots = b.new_empty(0)
    degree = len(S) - 1
    if degree > 0:
        companion = b.new_zeros((degree, degree))
        companion[1:, :-1] = torch.eye(degree - 1, dtype=b.dtype, device=b.device)
        companion[:, -1] = -S[:-1] / S[-1]
        complex_roots = torch.linalg.eigvals(companion)
        roots = complex_roots.real[(complex_roots.imag.abs() <= 1e-8) & (complex_roots.real.abs() <= 1)]
        for _ in range(4):
            trial = roots - evaluate(S, roots) / evaluate(derivative(S), roots)
            roots = torch.where(trial.abs() <= 1, trial, roots)
    omega = torch.cat((torch.linspace(0, torch.pi, 2048, dtype=b.dtype, device=b.device), roots.acos()))
    gamma = _oe_gamma(omega, b, f)
    d = (gamma.conj() * (gamma @ A.to(gamma.dtype))).sum(dim=1).real
    value, index = d.max(dim=0)
    return value, omega[index]


def _oe_information(b, f, omega, w, sigma):
    gamma = _oe_gamma(omega, b, f) / sigma
    return gamma.real.mT @ (w[:, None] * gamma.real) + gamma.imag.mT @ (w[:, None] * gamma.imag)


def _merge_spectrum(omega, weights, split):
    groups = torch.cat((split.new_zeros(1, dtype=torch.int64), split.to(torch.int64))).cumsum(0)
    count = int(groups[-1]) + 1
    mass = weights.new_zeros(count).scatter_add_(0, groups, weights)
    weighted = omega.new_zeros(count).scatter_add_(0, groups, omega * weights)
    return weighted / mass, mass / mass.sum()


def _oe_newton(b, f, omega, w, sigma, value, L=None):
    interior = (omega > 0) & (omega < torch.pi)
    n = w.numel()
    point = torch.cat((w, omega[interior]))

    def unpack(point):
        return omega.masked_scatter(interior, point[n:]), point[:n]

    def objective(point):
        om, wt = unpack(point)
        M = _oe_information(b, f, om, wt, sigma)
        if L is not None:
            return -(L * torch.linalg.solve(M, L)).sum()
        return torch.linalg.slogdet(M).logabsdet

    gradient = torch.autograd.functional.jacobian(objective, point)
    hessian = torch.autograd.functional.hessian(objective, point)
    constraint = torch.cat((w.new_ones(n), w.new_zeros(point.numel() - n)))
    bordered = point.new_zeros((point.numel() + 1, point.numel() + 1))
    bordered[:-1, :-1], bordered[:-1, -1], bordered[-1, :-1] = hessian, -constraint, constraint
    multiplier = b.numel() + f.numel() if L is None else value
    residual = torch.cat((gradient - multiplier * constraint, (w.sum() - 1)[None]))
    step, info = torch.linalg.solve_ex(bordered, -residual)
    candidate = point + step[:-1]
    om, wt = unpack(candidate)
    if bool(info == 0 and (wt > 0).all() and (om >= 0).all() and (om <= torch.pi).all()):
        trial = _oe_information(b, f, om, wt / wt.sum(), sigma)
        if L is not None:
            chol, info = torch.linalg.cholesky_ex(trial)
            if bool(info == 0 and (L * torch.cholesky_solve(L, chol)).sum() <= value):
                return om, wt / wt.sum()
            return None
        sign, logdet = torch.linalg.slogdet(trial)
        if bool(sign == 1 and logdet >= value):
            return om, wt / wt.sum()
    return None


def _elfving_atoms(b, f, omega, sigma):
    gamma = _oe_gamma(omega, b, f) / sigma
    return torch.stack((gamma.real, gamma.imag), dim=1)


def _elfving_candidate(b, f, c, omega, sigma, beta, u, h2, iteration):
    active = beta.norm(dim=1) > 0
    if not bool(active.any()):
        return None
    omega = omega[active]
    columns = _elfving_atoms(b, f, omega, sigma).reshape(-1, c.numel()).mT
    coefficients = beta[active].flatten()
    coefficients = coefficients + torch.linalg.pinv(columns) @ (c - columns @ coefficients)
    if bool((c - columns @ coefficients).norm() > 1e-12 * c.norm()):
        return None
    masses = coefficients.reshape(-1, 2).norm(dim=1)
    dot = float(u @ c)
    bound = min(1., dot**2 / (float(h2) * float(masses.sum())**2)) if dot > 0 and float(h2) > 0 else 0.
    weights = masses / masses.sum()
    keep = weights >= 1e-14
    omega, weights = omega[keep], weights[keep]
    omega, weights = _merge_spectrum(omega, weights, omega.diff() >= 1e-9)
    information = _oe_information(b, f, omega, weights, sigma)
    solution = torch.linalg.pinv(information, hermitian=True) @ c
    if bool((information @ solution - c).norm() > 1e-8 * c.norm()):
        return None
    amplitudes = torch.where((omega > 0) & (omega < torch.pi), (2 * weights).sqrt(), weights.sqrt())
    return dict(weights=weights, omegas=omega, information=information, value=c @ solution,
                efficiency_bound=bound, amplitudes=amplitudes, iterations=iteration)


@torch.enable_grad()
def _elfving_polish(b, f, c, omega, sigma, beta, u, h2):
    masses = beta.norm(dim=1)
    keep = masses > 1e-8 * masses.sum()
    if not bool(keep.any()) or not bool(h2 > 0):
        return ()
    selected = omega[keep]
    selected, fractions = _merge_spectrum(selected, masses[keep], selected.diff() >= 1e-2)
    masses = fractions * masses[keep].sum()
    selected = torch.where(selected < 1e-6, 0., torch.where(selected > torch.pi - 1e-6, torch.pi, selected))
    direction = u / h2.sqrt()
    scores = (_elfving_atoms(b, f, selected, sigma) @ direction).norm(dim=1)
    active = (scores >= 1 - 1e-3) & (masses >= 1e-3 * masses.sum())
    if not bool(active.any()):
        return ()
    pruned = _elfving_newton(b, f, c, selected[active], sigma, masses[active], direction)
    if pruned is not None:
        return (pruned,)
    if selected.numel() <= 4:
        return tuple(result for i in range(selected.numel())
                     if (result := _elfving_newton(
                         b, f, c, selected[torch.arange(len(selected), device=selected.device) != i],
                         sigma, masses[torch.arange(len(selected), device=selected.device) != i],
                         direction)) is not None)
    return ()


def _elfving_newton(b, f, c, selected, sigma, masses, direction):
    if not selected.numel():
        return None
    interior = (selected > 0) & (selected < torch.pi)
    p = c.numel()
    n = int(interior.sum())
    state = torch.cat((direction, selected[interior], masses)).detach()

    def unpack(z):
        return z[:p], selected.masked_scatter(interior, z[p:p + n]), z[p + n:]

    def residual(z):
        direction, atoms, mass = unpack(z)
        A = _elfving_atoms(b, f, atoms, sigma)
        projection = A @ direction
        squares = projection.square().sum(dim=1)
        represented = ((projection[:, None, :] @ A).squeeze(1) * mass[:, None]).sum(0)
        slopes = torch.autograd.grad(squares.sum(), atoms, create_graph=True)[0][interior] if n else c[:0]
        return torch.cat((represented - c, squares - 1, slopes))

    for iteration in range(30):
        state.requires_grad_()
        error = residual(state)
        if bool(error.norm() <= 1e-14 * c.norm()):
            break
        J = torch.autograd.functional.jacobian(residual, state, vectorize=True)
        step = torch.linalg.lstsq(J, -error.detach()).solution
        for backtrack in range(21):
            trial = (state + 2.**-backtrack * step).detach().requires_grad_()
            _, om, mass = unpack(trial)
            if (bool((mass > 0).all() and ((om >= 0) & (om <= torch.pi)).all())
                    and bool(residual(trial).norm() < error.norm())):
                state = trial.detach()
                break
        else:
            break
    if float(residual(state.requires_grad_()).norm().detach()) > 1e-12:
        return None
    direction, atoms, mass = unpack(state.detach())
    if not bool((mass > 0).all() and ((atoms >= 0) & (atoms <= torch.pi)).all()):
        return None
    order = atoms.argsort()
    atoms, mass = atoms[order], mass[order]
    return atoms, mass[:, None] * (_elfving_atoms(b, f, atoms, sigma) @ direction), direction, iteration


def _elfving_c(b, f, c, omega, sigma, tol, max_iter):
    """Refine a one-column contrast with the §247 representation certificate."""
    omega = torch.cat((omega, omega.new_tensor([0., torch.pi]))).unique(sorted=True)
    beta = c.new_zeros((omega.numel(), 2))
    y = torch.zeros_like(c)
    best = None
    for iteration in range(max_iter + 1):
        K = _elfving_atoms(b, f, omega, sigma).reshape(-1, c.numel()).mT
        step = .99 / torch.linalg.matrix_norm(K, ord=2)
        for _ in range(200):
            trial = beta - step * (K.mT @ y).reshape_as(beta)
            scale = (1 - step / trial.norm(dim=1).clamp_min(torch.finfo(c.dtype).tiny)).clamp_min(0)
            update = trial * scale[:, None]
            y = y + step * (K @ (2 * update - beta).flatten() - c)
            beta = update
        u = -y
        h2, next_omega = _continuum_max_d(b, f, torch.outer(u, u) / sigma**2)
        candidate = _elfving_candidate(b, f, c, omega, sigma, beta, u, h2, iteration)
        if candidate is not None and (best is None or candidate["efficiency_bound"] > best["efficiency_bound"]):
            best = candidate
        if best is not None and best["efficiency_bound"] >= 1 - tol:
            return best
        if iteration >= 2:
            for atoms, coefficients, direction, _ in _elfving_polish(b, f, c, omega, sigma, beta, u, h2):
                maximum, _ = _continuum_max_d(b, f, torch.outer(direction, direction) / sigma**2)
                candidate = _elfving_candidate(b, f, c, atoms, sigma, coefficients, direction, maximum, iteration)
                if candidate is not None and (best is None or candidate["efficiency_bound"] > best["efficiency_bound"]):
                    best = candidate
                if best is not None and best["efficiency_bound"] >= 1 - tol:
                    return best
        if iteration == max_iter:
            break
        if bool((omega - next_omega).abs().min() >= 1e-12):
            omega, order = torch.cat((omega, next_omega[None])).sort()
            beta = torch.cat((beta, beta.new_zeros((1, 2))))[order]
    if best is not None:
        return best
    weights = omega.new_full(omega.shape, 1 / omega.numel())
    information = _oe_information(b, f, omega, weights, sigma)
    solution = torch.linalg.pinv(information, hermitian=True) @ c
    estimable = bool((information @ solution - c).norm() <= 1e-12 * c.norm())
    amplitudes = torch.where((omega > 0) & (omega < torch.pi), (2 * weights).sqrt(), weights.sqrt())
    return dict(weights=weights, omegas=omega, information=information,
                value=c @ solution if estimable else c.new_tensor(float("inf")),
                efficiency_bound=0., amplitudes=amplitudes, iterations=iteration)


def input_spectrum_refine(
    b: torch.Tensor, f: torch.Tensor, *,
    start: dict[str, torch.Tensor | float | int] | None = None, sigma: float = 1.0,
    tol: float = 1e-10, max_iter: int = 500, criterion: str = "D",
    L: torch.Tensor | None = None, omega_c: float | None = None,
) -> dict[str, torch.Tensor | float | int]:
    """Refine a D or L/c OE spectrum with a float64 bound, not an interval enclosure (§244–§247)."""
    _validate_oe_model(b, f, sigma, 1)
    if not 0 <= tol < 1 or type(max_iter) is not int or max_iter < 0:
        raise ValueError("require 0 <= tol < 1 and nonnegative integer max_iter")
    if criterion not in ("D", "L"):
        raise ValueError(f"unknown criterion: {criterion!r}")
    L_mat = _oe_l_matrix(b, f, L, omega_c) if criterion == "L" else None
    if start is None:
        start = input_spectrum_design(b, f, criterion=criterion, L=L, omega_c=omega_c,
                                      n_grid=256, tol=1e-6, sigma=sigma)
    omega, w = start.get("omegas"), start.get("weights")
    if (not isinstance(omega, torch.Tensor) or not isinstance(w, torch.Tensor)
            or omega.ndim != 1 or omega.shape != w.shape or not omega.numel()
            or omega.dtype != torch.float64 or w.dtype != torch.float64
            or not bool(((omega >= 0) & (omega <= torch.pi)).all())
            or not bool(w.isfinite().all() and (w >= 0).all() and (w > 0).any())):
        raise ValueError("start requires float64 frequencies in [0, pi] and aligned nonnegative weights")
    omega, order = omega.to(b).sort()
    w = w.to(b)[order]
    keep = torch.nonzero(w >= 1e-3 * w.max(), as_tuple=True)[0]
    omega, w = _merge_spectrum(omega[keep], w[keep], keep.diff() != 1)
    p = b.numel() + f.numel()
    for iteration in range(max_iter + 1):
        M = _oe_information(b, f, omega, w, sigma)
        if L_mat is None:
            chol = torch.linalg.cholesky(M)
            value = 2 * chol.diagonal().log().sum()
            maximum, maximum_omega = _continuum_max_d(b, f, torch.cholesky_inverse(chol) / sigma**2)
            bound = min(1.0, p / float(maximum))
            singular = False
        else:
            eye = torch.eye(p, dtype=M.dtype, device=M.device)
            eps = torch.linalg.matrix_norm(M, ord=2).clamp_min(1) * 2**-26
            Y = torch.linalg.solve(M + eps * eye, L_mat)
            maximum, _ = _continuum_max_d(b, f, (Y @ Y.mT) / sigma**2)
            solution = torch.linalg.pinv(M, hermitian=True) @ L_mat
            value = (L_mat * solution).sum()
            estimable = torch.allclose(M @ solution, L_mat, rtol=1e-8, atol=1e-12)
            if not estimable:
                value = M.new_tensor(float("inf"))
                bound = 0.0
            elif not bool(maximum > 0):
                bound = 1.0 if not bool(L_mat.any()) else 0.0
            else:
                bound = min(1.0, float((L_mat * Y).sum().square() / (maximum * value)))
            chol, info = torch.linalg.cholesky_ex(M)
            singular = bool(info != 0)
        if bound >= 1 - tol or iteration == max_iter or singular:
            if L_mat is not None and L_mat.shape[1] == 1 and bound < 1 - tol:
                return _elfving_c(b, f, L_mat[:, 0], omega, sigma, tol, max_iter)
            amplitudes = torch.where((omega > 0) & (omega < torch.pi), (2 * w).sqrt(), w.sqrt())
            return dict(weights=w, omegas=omega, information=M, value=value,
                        efficiency_bound=bound, amplitudes=amplitudes, iterations=iteration)
        proposal = (_oe_newton(b, f, omega, w, sigma, value) if L_mat is None
                    else _oe_newton(b, f, omega, w, sigma, value, L_mat))
        if proposal is None:
            if L_mat is None:
                atom = _oe_information(b, f, maximum_omega[None], w.new_ones(1), sigma)
                whitened = torch.linalg.solve_triangular(chol, atom, upper=False)
                whitened = torch.linalg.solve_triangular(chol, whitened.mT, upper=False).mT
                slopes = torch.linalg.eigvalsh(whitened).clamp_min(0) - 1
                lo, hi = 0., 1.
                for _ in range(60):
                    mid = (lo + hi) / 2
                    if bool((slopes / (1 + mid * slopes)).sum() > 0):
                        lo = mid
                    else:
                        hi = mid
                step = (lo + hi) / 2
            else:
                exact = torch.cholesky_solve(L_mat, chol)
                _, maximum_omega = _continuum_max_d(b, f, (exact @ exact.mT) / sigma**2)
                gamma = _oe_gamma(maximum_omega[None], b, f)[0] / sigma
                step = _bisect_l_step(chol, gamma.real, gamma.imag, L_mat)
            omega, w = torch.cat((omega, maximum_omega[None])), torch.cat(((1 - step) * w, w.new_tensor([step])))
        else:
            omega, w = proposal
        omega, order = omega[w >= 1e-14].sort()
        w = w[w >= 1e-14][order]
        omega, w = _merge_spectrum(omega, w, omega.diff() >= 1e-9)
