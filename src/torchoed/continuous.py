"""Continuous quadratic-design certificates from P4_GATE §166 and §173."""
import itertools
import torch

from ._validation import budget, integer
from .features import polynomial_features
from .approximate import approximate_design


def _certificate(X: torch.Tensor, weights: torch.Tensor, criterion: str,
                 B: torch.Tensor | None, depth: int, max_elements: int,
                 region: str, method: str = "bernstein") -> dict[str, float]:
    bad_x = ((X.square().sum(1) > 1 + 1e-12).any() if region == "ball" else
             ((X < -1e-12).any() or (X.sum(1) > 1 + 1e-12).any()) if region == "simplex" else
             (X.abs() > 1).any())
    if (not isinstance(X, torch.Tensor) or X.dtype != torch.float64 or X.ndim != 2
            or not 1 <= X.shape[1] <= 6 or not bool(torch.isfinite(X).all()) or bool(bad_x)):
        msg = "the unit ball" if region == "ball" else "the standard simplex" if region == "simplex" else "[-1,1]"
        raise ValueError(f"X must be finite float64 (s,k), 1<=k<=6, inside {msg}")
    if (not isinstance(weights, torch.Tensor) or weights.dtype != X.dtype
            or weights.device != X.device or weights.shape != (len(X),)
            or not bool(torch.isfinite(weights).all()) or bool((weights < 0).any())
            or abs(float(weights.sum()) - 1) > 1e-12):
        raise ValueError("weights must match X, be nonnegative and sum to 1")
    if criterion not in ("D", "A", "I") or (criterion != "I" and B is not None):
        raise ValueError("criterion must be D/A/I; B is only used for I")
    if region == "ball" and method not in ("bernstein", "taylor"):
        raise ValueError("method must be 'bernstein' or 'taylor'")
    integer(depth, "depth", 0)
    k = X.shape[1]
    if region != "simplex" and method != "taylor":
        budget((5 * 2**depth,), max_elements)
    p = 1+2*k+k*(k-1)//2
    F = polynomial_features(X, 2, max_elements=len(X)*p)
    if criterion == "I":
        if (not isinstance(B, torch.Tensor) or B.dtype != X.dtype or B.device != X.device
                or B.shape != (p, p) or not bool(torch.isfinite(B).all())
                or not torch.allclose(B, B.mT) or bool((torch.linalg.eigvalsh(B) < 0).any())
                or not bool(B.abs().any())):
            raise ValueError("I requires nonzero symmetric PSD float64 B matching X")
    M = F.mT @ (weights[:, None] * F)
    L, info = torch.linalg.cholesky_ex(M)
    if info.item():
        raise ValueError("design information must be positive definite")
    H = torch.cholesky_inverse(L)
    Q = H if criterion == "D" else H @ H if criterion == "A" else H @ B @ H
    value = float(2 * L.diagonal().log().sum() if criterion == "D" else
                  H.trace() if criterion == "A" else (B @ H).trace())
    upper = (_simplex_max(Q, k, depth, X, max_elements) if region == "simplex" else
             _ball_taylor_max(Q, k, depth, X, max_elements) if region == "ball" and method == "taylor" else
             _bernstein_max(Q, k, depth, X, max_elements, ball=(region == "ball"))[0])
    return dict(upper=upper, efficiency_bound=(p if criterion == "D" else value)/upper,
                value=value if criterion == "D" else -value)


def box_certificate(X: torch.Tensor, weights: torch.Tensor, criterion: str = "D", *,
                    B: torch.Tensor | None = None, depth: int = 3,
                    max_elements: int = 10_000_000) -> dict[str, float]:
    """Bernstein box bound for full quadratic designs on [-1,1]^k (P4_GATE §166).

    Float64 bounds, not interval certificates; memory is at most max_elements
    coefficients per tile; work is (5*2**depth)**k.
    Only q=2 models are supported, using fixed n=4 sensitivity coefficients.
    I requires a nonzero symmetric PSD moment matrix in polynomial_features order.
    `value` is log det M for D and -tr(B M^-1) for A/I (the `approximate_design` sign).
    """
    return _certificate(X, weights, criterion, B, depth, max_elements, "box")


def ball_certificate(X: torch.Tensor, weights: torch.Tensor, criterion: str = "D", *,
                     B: torch.Tensor | None = None, depth: int = 3,
                     max_elements: int = 10_000_000,
                     method: str = "bernstein") -> dict[str, float]:
    """Ball bound for full quadratic designs on {||x||<=1} (P4_GATE §173, §182).

    method="bernstein" (§173) converges at O(2**-depth). method="taylor" (§182) uses a
    separable quadratic dual on uniform boxes with local gap <= (H*k + 1)*h**2 and level
    gap <= 4*(H*k + 1)*4**-depth. Float64 bounds, not interval certificates.
    Only q=2 models are supported; I requires a nonzero symmetric PSD moment matrix.
    `value` is log det M for D and -tr(B M^-1) for A/I (the `approximate_design` sign).
    """
    return _certificate(X, weights, criterion, B, depth, max_elements, "ball", method=method)


def simplex_certificate(X: torch.Tensor, weights: torch.Tensor, criterion: str = "D", *,
                        B: torch.Tensor | None = None, depth: int = 3,
                        max_elements: int = 10_000_000) -> dict[str, float]:
    """Bernstein simplex bound for full quadratic designs on {x>=0, sum x<=1} (P4_GATE §173).

    Uses exact degree-4 principal-lattice Bernstein interpolation on the 2**(k*depth) Kuhn
    child simplices. Float64 bounds, not interval certificates; convergence is O(4**-depth);
    cost is O(2**(k*depth) * D**2) where D = comb(k + 4, 4).
    """
    return _certificate(X, weights, criterion, B, depth, max_elements, "simplex")


def _simplex_max(Q, k, depth, X, max_elements) -> float:
    p = 1 + 2 * k + k * (k - 1) // 2
    betas = [[c.count(j) for j in range(k + 1)]
             for c in itertools.combinations_with_replacement(range(k + 1), 4)]
    D = len(betas)
    budget((D, max(D, p)), max_elements)
    fact = (1, 1, 2, 6, 24)
    lam = X.new_tensor(betas) / 4.0
    coeff = 24 / X.new_tensor([[fact[v] for v in b] for b in betas]).prod(1)
    E = coeff[None, :] * (lam[:, None, :] ** X.new_tensor(betas)[None, :, :]).prod(-1)
    C = torch.linalg.inv(E)
    m, batch_limit = 2**depth, max(1, max_elements // (D * max(D, p)))
    perms = [(pi, [pi.index(j) for j in range(k)]) for pi in itertools.permutations(range(k))]
    best, batch = -float("inf"), []

    def flush():
        nonlocal best
        Vy = X.new_tensor(batch)
        Vx = Vy.clone()
        Vx[..., 1:] -= Vy[..., :-1]
        Vx /= m
        Z = torch.einsum("dj,bjk->bdk", lam, Vx)
        F = polynomial_features(Z.reshape(-1, k), 2, max_elements=len(batch) * D * p)
        P = (F * (F @ Q)).sum(1).reshape(len(batch), D)
        best = max(best, float((P @ C.mT).max()))
        batch.clear()

    for cell in itertools.combinations_with_replacement(range(m), k):
        for pi, pos in perms:
            if all(cell[j] < cell[j + 1] or pos[j + 1] < pos[j] for j in range(k - 1)):
                v = list(cell)
                verts = [v.copy()]
                for idx in pi:
                    v[idx] += 1
                    verts.append(v.copy())
                batch.append(verts)
                if len(batch) >= batch_limit:
                    flush()
    if batch:
        flush()
    return best


def _bernstein_max(Q, k, depth, X, max_elements, ball: bool = False) -> tuple[float, int]:
    unit = torch.eye(k, dtype=torch.int64, device=X.device)
    i, j = torch.triu_indices(k, k, offset=1, device=X.device)
    exponents = torch.cat((unit.new_zeros((1, k)), unit, 2 * unit, unit[i] + unit[j]))
    sums = exponents[:, None, :] + exponents[None, :, :]
    indices = (sums * unit.new_tensor([5**i for i in range(k-1, -1, -1)])).sum(-1)
    power = X.new_zeros((5,) * k)
    power.view(-1).scatter_add_(0, indices.flatten(), Q.flatten())
    choose = ((1,), (1, 1), (1, 2, 1), (1, 3, 3, 1), (1, 4, 6, 4, 1))
    T = X.new_tensor([[choose[a][b]*2**b*(-1)**(a-b) if b<=a else 0
                       for a in range(5)] for b in range(5)])
    A = X.new_tensor([[choose[j][a]/choose[4][a] if a<=j else 0
                       for a in range(5)] for j in range(5)])
    left = X.new_tensor([[choose[j][i]/2**j if i<=j else 0
                          for i in range(5)] for j in range(5)])
    right = X.new_tensor([[choose[4-j][i-j]/2**(4-j) if i>=j else 0
                           for i in range(5)] for j in range(5)])
    leaves = [torch.eye(5, dtype=X.dtype, device=X.device)]
    for _ in range(depth):
        leaves = [child @ parent for parent in leaves for child in (left, right)]
    transform = torch.cat(leaves) @ A @ T
    side = 5*2**depth
    a = next(i for i in range(k) if side**(k-i) <= max_elements)
    d2 = tail_d2 = None
    if ball:
        s = 2 / 2**depth
        lo = -1 + torch.arange(2**depth, dtype=X.dtype, device=X.device) * s
        d2 = torch.maximum(lo, -(lo + s)).clamp_min(0).square().repeat_interleave(5)
        tail_d2 = d2.new_zeros((1,) * (k - a))
        for axis in range(k - a):
            tail_d2 = tail_d2 + d2.reshape((1,) * axis + (side,) + (1,) * (k - a - 1 - axis))
    best, flat = -float("inf"), 0
    for prefix in itertools.product(range(side), repeat=a):
        prefix_d2 = sum(float(d2[row]) for row in prefix) if d2 is not None else 0.0
        if prefix_d2 > 1:
            continue
        tile = power
        for row in prefix:
            tile = torch.tensordot(transform[row], tile, dims=([0], [0]))
        for axis in range(k-a):
            tile = torch.tensordot(transform, tile, dims=([1], [axis])).movedim(0, axis)
        if tail_d2 is not None:
            tile.masked_fill_(tail_d2 + prefix_d2 > 1, -float("inf"))
        value, index = tile.reshape(-1).max(0)
        if float(value) > best:
            best = float(value)
            flat = sum(row*side**(k-i-1) for i, row in enumerate(prefix))+int(index)
    return best, flat


def _poly_hessian_bound(Q: torch.Tensor, k: int) -> float:
    unit = torch.eye(k, dtype=torch.int64, device=Q.device)
    ii, jj = torch.triu_indices(k, k, offset=1, device=Q.device)
    exp = torch.cat((unit.new_zeros((1, k)), unit, 2 * unit, unit[ii] + unit[jj]))
    sums = (exp[:, None, :] + exp[None, :, :]).reshape(-1, k)
    uniq, inv = torch.unique(sums, dim=0, return_inverse=True)
    coeff = Q.new_zeros(len(uniq))
    coeff.scatter_add_(0, inv, Q.reshape(-1))
    abs_c = coeff.abs()
    u = uniq.to(dtype=Q.dtype)
    H_mat = (u[:, :, None] * u[:, None, :] * abs_c[:, None, None]).sum(0)
    idx = torch.arange(k, device=Q.device)
    H_mat[idx, idx] = (u * (u - 1.0) * abs_c[:, None]).sum(0)
    return float(H_mat.square().sum().sqrt())


def _poly_val_grad(Q: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    k = z.shape[1]
    F = polynomial_features(z, 2, max_elements=max(1, z.shape[0] * Q.shape[0]))
    q = F @ Q
    val = (F * q).sum(1)
    v = 2.0 * q
    g = v[:, 1:1 + k] + 2.0 * z * v[:, 1 + k:1 + 2 * k]
    if k > 1:
        ii, jj = torch.triu_indices(k, k, offset=1, device=z.device)
        cross = v[:, 1 + 2 * k:]
        g = g.clone()
        g.index_add_(1, ii, z[:, jj] * cross)
        g.index_add_(1, jj, z[:, ii] * cross)
    return val, g


def _ball_taylor_box_bound(Q: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor,
                           H_val: float, h: float, bisections: int | None) -> torch.Tensor:
    z = torch.zeros_like(lo).clamp(lo, hi)
    z2 = z.square().sum(1)
    Pz, g = _poly_val_grad(Q, z)
    gz = (g * z).sum(1)
    pad = 0.5 * H_val * lo.shape[1] * h * h
    ub = Pz.clone()
    y0 = torch.where(g > 0, hi, torch.where(g < 0, lo, z))
    free = (z2 < 1.0) & (y0.square().sum(1) <= 1.0)
    ub[free] = Pz[free] - gz[free] + (g[free] * y0[free]).sum(1) + pad
    active = (z2 < 1.0) & ~free
    if bool(active.any()):
        la, ua, ga = lo[active], hi[active], g[active]
        t_hi = torch.ones(len(la), dtype=lo.dtype, device=lo.device)
        while True:
            infeas = (ga / (2.0 * t_hi[:, None])).clamp(la, ua).square().sum(1) > 1.0
            if not bool(infeas.any()):
                break
            t_hi = torch.where(infeas, 2.0 * t_hi, t_hi)
        t_lo = torch.where(t_hi > 1.0, 0.5 * t_hi, torch.zeros_like(t_hi))
        steps = 100 if bisections is None else bisections
        for _ in range(steps):
            if bisections is None:
                y_hi = (ga / (2.0 * t_hi[:, None])).clamp(la, ua)
                if not bool((t_hi * (1.0 - y_hi.square().sum(1)).clamp_min(0.0) > h * h).any()):
                    break
            t_mid = 0.5 * (t_lo + t_hi)
            feas = (ga / (2.0 * t_mid[:, None])).clamp(la, ua).square().sum(1) <= 1.0
            t_hi = torch.where(feas, t_mid, t_hi)
            t_lo = torch.where(feas, t_lo, t_mid)
        y = (ga / (2.0 * t_hi[:, None])).clamp(la, ua)
        D = t_hi + (ga * y - t_hi[:, None] * y.square()).sum(1)
        ub[active] = Pz[active] - gz[active] + D + pad
    return ub


def _ball_taylor_level(Q: torch.Tensor, k: int, level: int, device: torch.device,
                       dtype: torch.dtype, max_elements: int = 10_000_000, *,
                       H: float | None = None, bisections: int | None = None) -> float:
    H_val = _poly_hessian_bound(Q, k) if H is None else float(H)
    n = 2**level
    h = 2.0 / n
    lo_1d = -1.0 + torch.arange(n, dtype=dtype, device=device) * h
    hi_1d = lo_1d + h
    d2_1d = torch.maximum(lo_1d, -hi_1d).clamp_min(0.0).square()
    batch_limit = max(1, max_elements // max(1, 8 * Q.shape[0]))
    a = next((i for i in range(k + 1) if n**(k - i) <= batch_limit), k)
    if k - a > 0:
        grid = torch.cartesian_prod(*([torch.arange(n, device=device)] * (k - a))).reshape(-1, k - a)
        tail_d2 = d2_1d[grid].sum(1)
        keep = tail_d2 <= 1.0
        grid, tail_d2 = grid[keep], tail_d2[keep]
        tail_lo, tail_hi = lo_1d[grid], hi_1d[grid]
    else:
        tail_d2 = torch.zeros(1, dtype=dtype, device=device)
        tail_lo = tail_hi = torch.empty((1, 0), dtype=dtype, device=device)
    best = -float("inf")
    for prefix in itertools.product(range(n), repeat=a):
        prefix_d2 = sum(float(d2_1d[idx]) for idx in prefix)
        if prefix_d2 > 1.0:
            continue
        mask = tail_d2 + prefix_d2 <= 1.0
        if not bool(mask.any()):
            continue
        m = int(mask.sum())
        if a > 0:
            p_idx = torch.tensor(prefix, device=device)
            lo = torch.cat((lo_1d[p_idx].expand(m, a), tail_lo[mask]), dim=1)
            hi = torch.cat((hi_1d[p_idx].expand(m, a), tail_hi[mask]), dim=1)
        else:
            lo, hi = tail_lo[mask], tail_hi[mask]
        best = max(best, float(_ball_taylor_box_bound(Q, lo, hi, H_val, h, bisections).max()))
    return best


def _ball_taylor_max(Q: torch.Tensor, k: int, depth: int, X: torch.Tensor,
                     max_elements: int) -> float:
    H_val = _poly_hessian_bound(Q, k)
    best = float("inf")
    for level in range(depth + 1):
        best = min(best, _ball_taylor_level(Q, k, level, X.device, X.dtype, max_elements, H=H_val))
    return best


def _vertex_alpha(d, h, p, C, criterion):
    if criterion == "D":
        return (d-p)/(p*(d-1)) if d > p else 0.
    if h <= C:
        return 0.
    a, b, gap = C*d*d-h*d, 2*(C*d-h), h-C
    t = 2*gap/(b+(b*b+4*a*gap)**.5)
    return t/(1+t)


def continuous_design(k: int, criterion: str = "D", *, B: torch.Tensor | None = None,
                      X0: torch.Tensor | None = None, tol: float = 1e-6, max_iter: int = 200,
                      depth: int = 3, max_depth: int = 6,
                      max_elements: int = 10_000_000) -> dict[str, torch.Tensor | float | int | str]:
    """Full quadratic vertex-direction design on [-1,1]^k (P4_GATE §168).

    Float64 bounds, not interval certificates. I requires positive-definite B.
    Memory is at most max_elements coefficients per tile; work is (5*2**depth)**k.
    `value` is log det M for D and -tr(B M^-1) for A/I (the `approximate_design` sign).
    """
    integer(k, "k"); integer(max_iter, "max_iter", 0)
    integer(depth, "depth", 0); integer(max_depth, "max_depth", 0)
    if k > 6 or type(tol) not in (float, int) or not 0 < tol < 1 or depth > max_depth:
        raise ValueError("require k<=6, 0<tol<1 and 0<=depth<=max_depth")
    budget((5*2**max_depth,), max_elements)
    p = 1+2*k+k*(k-1)//2
    if X0 is not None and (not isinstance(X0, torch.Tensor) or X0.ndim != 2
                           or X0.shape[1] != k or len(X0) < p):
        raise ValueError("X0 must have shape (s,k), s>=p")
    device = X0.device if X0 is not None else B.device if isinstance(B, torch.Tensor) else "cpu"
    axis = torch.tensor([-1., 0., 1.], dtype=torch.float64, device=device)
    X = torch.cartesian_prod(*[axis]*k).reshape(-1, k) if X0 is None else X0.clone()
    weights = X.new_full((len(X),), 1/len(X))
    box_certificate(X, weights, criterion, B=B, depth=depth, max_elements=max_elements)
    if criterion == "I":
        torch.linalg.cholesky(B)
    if criterion != "I":
        B = torch.eye(p, dtype=X.dtype, device=X.device)
    for it in range(max_iter+1):
        F = polynomial_features(X, 2, max_elements=len(X)*p)
        L = torch.linalg.cholesky(F.mT@(weights[:, None]*F))
        H = torch.cholesky_inverse(L)
        Q = H if criterion == "D" else H@H if criterion == "A" else H@B@H
        C = float(H.trace() if criterion == "A" else (B@H).trace())
        value = float(2*L.diagonal().log().sum()) if criterion == "D" else -C
        tau = p if criterion == "D" else C
        upper, flat = _bernstein_max(Q, k, depth, X, max_elements)
        bound = tau/upper
        reason = "target" if bound >= 1-tol else "max_iter" if it == max_iter else ""
        if reason:
            break
        side, h = 5*2**depth, 2/2**depth
        centre, greville = [], []
        for _ in range(k):
            row = flat % side; flat //= side
            lo = -1+(row//5)*h
            centre.append(lo+h/2); greville.append(lo+(row%5)*h/4)
        points = X.new_tensor([centre[::-1], greville[::-1]])
        features = polynomial_features(points, 2)
        scores = (features*(features@Q)).sum(1)
        best = int(scores.argmax()); v, point = features[best], points[best]
        if float(scores[best]) <= tau:
            if depth < max_depth:
                depth += 1
                continue
            reason = "depth_cap"
            break
        alpha = _vertex_alpha(float(v@H@v), float(scores[best]), p, C, criterion)
        weights = (1-alpha)*weights
        same = (X-point).abs().amax(1) <= 1e-12
        if bool(same.any()):
            weights[same.nonzero()[0, 0]] += alpha
        else:
            X = torch.cat((X, point[None])); weights = torch.cat((weights, weights.new_tensor([alpha])))
        F = polynomial_features(X, 2, max_elements=len(X)*p)
        L = torch.linalg.cholesky(F.mT@(weights[:, None]*F))
        before = float(2*L.diagonal().log().sum() if criterion == "D" else
                       -torch.cholesky_solve(B, L).trace())
        r = approximate_design(F, criterion, B=B if criterion == "I" else None, initial_weights=weights)
        if float(r["value"]) >= before:
            weights = r["weights"]
        keep = weights != 0
        X, weights = X[keep], weights[keep]
    return dict(X=X, weights=weights, value=value, upper=upper,
                efficiency_bound=bound, depth=depth, iterations=it, reason=reason)
