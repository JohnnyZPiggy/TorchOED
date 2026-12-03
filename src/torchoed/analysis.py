"""Float64 least squares (§123–§124) and random-intercept REML (§136–§138)."""
import torch


def _f_survival(f, d1, d2):
    a, b = f.new_tensor(d1 / 2), torch.as_tensor(d2, dtype=f.dtype, device=f.device) / 2
    positive = torch.where((f <= 0) | f.isinf(), 1., f)
    denominator = d2 + d1 * positive
    xb, x = d2 / denominator, d1 * positive / denominator
    direct = xb < (b + 1) / (a + b + 2)
    def beta(y, yb, p, q):
        def guard(v):
            return torch.where(v.abs() < 1e-300, 1e-300, v)
        c, d = torch.ones_like(y), 1 / guard(1 - (p + q) * y / (p + 1))
        h = d.clone()
        for m in range(1, 4001):
            for aa in (m * (q - m) * y / ((p + 2*m - 1) * (p + 2*m)),
                       -(p + m) * (p + q + m) * y / ((p + 2*m) * (p + 2*m + 1))):
                d, c = 1 / guard(1 + aa * d), guard(1 + aa / c)
                delta = d * c
                h = h * delta
            if (delta - 1).abs().max() <= 1e-15:
                break
        return ((p+q).lgamma()-p.lgamma()-q.lgamma()+p*y.log()+q*yb.log()).exp()*h/p
    value = torch.empty_like(f)
    if direct.any():
        value[direct] = beta(xb[direct], x[direct], b, a)
    if (~direct).any():
        value[~direct] = 1 - beta(x[~direct], xb[~direct], a, b)
    return torch.where(f <= 0, 1., torch.where(f.isinf(), 0., value))


def fit_least_squares(X: torch.Tensor, Y: torch.Tensor, *, terms: tuple[int, ...] | None = None,
                      intercept: bool = True) -> dict[str, torch.Tensor | int | dict[str, torch.Tensor | int] | None]:
    """Fit full-rank OLS; return coefficients, type I ANOVA, LOF and diagnostics.

    X must be float64, n > p. Y is (n,) or (n,J) on X's device.
    With intercept=True the first term must be the constant column alone.
    F/t p-values have relative accuracy 1e-12 for total df <= 200 and 1e-10 for total df <= 10000; no claim below 1e-300 (see §154).
    """
    if X.ndim != 2 or X.dtype != torch.float64:
        raise ValueError('X must be 2-D float64')
    n, p = X.shape
    if Y.ndim not in (1, 2) or Y.shape[0] != n or Y.dtype != X.dtype or Y.device != X.device or n <= p:
        raise ValueError('Y must match X in rows, dtype and device; require n > p')
    terms = (1,) * p if terms is None else terms
    if not isinstance(terms, tuple) or any(type(c) is not int or c <= 0 for c in terms) or sum(terms) != p:
        raise ValueError('terms must be positive ints summing to p')
    if torch.linalg.matrix_rank(X) != p:
        raise ValueError('X must have full column rank')
    single = Y.ndim == 1
    y = Y[:, None] if single else Y
    Q, R = torch.linalg.qr(X, mode='reduced')
    z = Q.mT @ y
    coef = torch.linalg.solve_triangular(R, z, upper=True)
    e = y - Q @ z
    rss, nu = e.square().sum(0), n - p
    sigma2 = rss / nu
    ri = torch.linalg.solve_triangular(R, torch.eye(p, dtype=X.dtype, device=X.device), upper=True)
    se = ri.square().sum(1).sqrt()[:, None] * sigma2.sqrt()
    stat = coef / se
    h = Q.square().sum(1)
    h = torch.where(h >= 1 - 10 * torch.finfo(X.dtype).eps, 1., h)
    student = e / (sigma2[None, :] * (1 - h[:, None])).sqrt()
    student = student.masked_fill(h[:, None] == 1, torch.nan)
    cooks = student.square() * h[:, None] / (p * (1 - h[:, None]))
    df = torch.tensor(terms, device=X.device)
    ss = torch.stack([v.square().sum(0) for v in z.split(terms)])
    if intercept:
        df, ss = df[1:], ss[1:]
    f = ss / df[:, None] / sigma2
    prob = torch.stack([_f_survival(row, int(d), nu) for row, d in zip(f, df)]) if len(df) else f.clone()
    def out(v):
        return v.squeeze(-1) if single else v
    anova = dict(df=df, ss=out(ss), f=out(f), p=out(prob), ss_resid=out(rss))
    _, groups, counts = torch.unique(X, dim=0, return_inverse=True, return_counts=True)
    G = len(counts)
    lof = None
    if G > p and n > G:
        means = y.new_zeros((G, y.shape[1])).index_add_(0, groups, y) / counts[:, None]
        pe = (y - means[groups]).square().sum(0)
        sl = rss - pe
        fl = sl / (G - p) / (pe / (n - G))
        lof = dict(df_lof=G-p, ss_lof=out(sl), df_pe=n-G, ss_pe=out(pe), f=out(fl), p=out(_f_survival(fl, G-p, n-G)))
    return dict(coef=out(coef), se=out(se), t=out(stat), p_t=out(_f_survival(stat.square(), 1, nu)),
                sigma2=out(sigma2), df_resid=nu, qr_r=R, anova=anova, lack_of_fit=lof,
                residuals=out(e), leverage=h, studentized=out(student), cooks=out(cooks))


def residual_bootstrap(X: torch.Tensor, y: torch.Tensor, *, B: int = 999, level: float = 0.95,
                       generator: torch.Generator | None = None, indices: torch.Tensor | None = None,
                       max_elements: int = 10_000_000) -> dict[str, torch.Tensor]:
    """Modified-residual bootstrap with type-7 percentile intervals (§143–§144).

    Explicit indices are zero-based (n, B); returned coefficients are (B, p).
    Float64 only. Seeded draws are reproducible within TorchOED, not across R.
    """
    if X.ndim != 2 or X.dtype != torch.float64:
        raise ValueError('X must be 2-D float64')
    n, p = X.shape
    if y.shape != (n,) or y.dtype != X.dtype or y.device != X.device or n <= p:
        raise ValueError('y must match X; require n > p')
    if not 0 < level < 1 or (generator is not None and indices is not None):
        raise ValueError('require 0 < level < 1; choose generator or indices')
    if indices is not None:
        if (indices.ndim != 2 or indices.shape[0] != n or indices.device != X.device
                or indices.dtype not in (torch.int32, torch.int64)):
            raise ValueError('indices must be an integer (n, B) matrix on X device')
        B = indices.shape[1]
        if (indices < 0).any() or (indices >= n).any():
            raise ValueError('indices must lie in [0, n)')
    if type(B) is not int or B < 1 or n * B > max_elements:
        raise ValueError('require positive B and n * B <= max_elements')
    if torch.linalg.matrix_rank(X) != p:
        raise ValueError('X must have full column rank')
    Q, R = torch.linalg.qr(X, mode='reduced')
    fitted = Q @ (Q.T @ y)
    h = Q.square().sum(1)
    if (h >= 1).any():
        raise ValueError('require leverage < 1')
    r = (y - fitted) / (1 - h).sqrt()
    r = r - r.mean()
    if indices is None:
        indices = torch.randint(n, (n, B), generator=generator, device=X.device)
    responses = fitted[:, None] + r[indices]
    coef = torch.linalg.solve_triangular(R, Q.T @ responses, upper=True).T
    ordered = coef.sort(dim=0).values
    def quantile(q):
        g = (B - 1) * q
        j = int(g)
        return ordered[j] + (g - j) * (ordered[min(j + 1, B - 1)] - ordered[j])
    alpha = 1 - level
    return dict(coef=coef, lower=quantile(alpha / 2), upper=quantile(1 - alpha / 2), indices=indices)


def fit_least_squares_batched(X: torch.Tensor, Y: torch.Tensor) -> dict[str, torch.Tensor]:
    """Fit full-rank float64 designs (D, n, p), returning (D, p) coef and SE."""
    if X.ndim != 3 or X.dtype != torch.float64:
        raise ValueError('X must be 3-D float64')
    D, n, p = X.shape
    if Y.shape != (D, n) or Y.dtype != X.dtype or Y.device != X.device or n <= p:
        raise ValueError('Y must match X; require n > p')
    if (torch.linalg.matrix_rank(X) != p).any():
        raise ValueError('each X slice must have full column rank')
    Q, R = torch.linalg.qr(X, mode='reduced')
    z = Q.mT @ Y[..., None]
    coef = torch.linalg.solve_triangular(R, z, upper=True).squeeze(-1)
    sigma2 = (Y - (Q @ z).squeeze(-1)).square().sum(-1) / (n - p)
    ri = torch.linalg.solve_triangular(R, torch.eye(p, dtype=X.dtype, device=X.device).expand(D, p, p), upper=True)
    return dict(coef=coef, se=(sigma2[:, None] * ri.square().sum(-1)).sqrt())


def fit_reml(X: torch.Tensor, y: torch.Tensor, groups: tuple[torch.Tensor, ...]) -> dict[str, torch.Tensor | int]:
    """Dense CPU float64 REML for 1–3 identifiable random intercepts (§136–§138).

    Return coef, se, Satterthwaite df, t, variance (groups then residual),
    loglik, iterations, cov, cov_grad and variance_cov (§147).
    Zero/boundary group variances are outside this API.
    """
    if X.ndim != 2 or X.dtype != torch.float64 or X.device.type != 'cpu':
        raise ValueError('X must be 2-D CPU float64')
    n, p = X.shape
    if y.shape != (n,) or y.dtype != X.dtype or y.device != X.device or n <= p:
        raise ValueError('y must match X in rows, dtype and device; require n > p')
    if torch.linalg.matrix_rank(X) != p:
        raise ValueError('X must have full column rank')
    if not isinstance(groups, tuple) or not 1 <= len(groups) <= 3:
        raise ValueError('groups must be a tuple of 1–3 integer label tensors')
    kernels = [torch.eye(n, dtype=X.dtype)]
    for g, labels in enumerate(groups):
        if labels.shape != (n,) or labels.device != X.device or labels.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise ValueError(f'grouping {g} must contain n integer labels on X device')
        _, ids = torch.unique(labels, return_inverse=True)
        Z = torch.nn.functional.one_hot(ids).to(X.dtype)
        K = Z @ Z.T
        if Z.shape[1] == n or torch.linalg.matrix_rank(torch.cat((X, Z), 1)) == p:
            raise ValueError(f'grouping {g} is not identifiable with X')
        if any(torch.equal(K, other) for other in kernels[1:]):
            raise ValueError(f'grouping {g} duplicates a partition')
        kernels.append(K)
    K = torch.stack(kernels)

    def fit(variance):
        chol = torch.linalg.cholesky((variance[:, None, None] * K).sum(0))
        WX = torch.cholesky_solve(X, chol)
        cchol = torch.linalg.cholesky(X.T @ WX)
        C = torch.cholesky_inverse(cchol)
        beta = C @ WX.T @ y
        r = y - X @ beta
        ll = -.5 * ((n-p) * X.new_tensor(2*torch.pi).log() + 2*chol.diag().log().sum()
                    + 2*cchol.diag().log().sum() + r @ torch.cholesky_solve(r[:, None], chol)[:, 0])
        return ll, beta, C, WX, chol

    def loss(phi):
        return -fit(phi.exp())[0]

    resid = y - X @ torch.linalg.lstsq(X, y).solution
    phi = (resid.square().sum() / (n-p)).log().repeat(len(K)).detach()
    last_step = float('inf')
    for iteration in range(1, 201):
        phi.requires_grad_()
        value = loss(phi)
        grad = torch.autograd.grad(value, phi)[0].detach()
        norm = float(grad.abs().max())
        if norm <= 1e-11 * max(1, n-p) and last_step <= 1e-10:
            break
        hess = torch.autograd.functional.hessian(loss, phi).detach()
        hchol, info = torch.linalg.cholesky_ex(hess)
        if info != 0:
            _, _, C, WX, chol = fit(phi.detach().exp())
            P = torch.cholesky_inverse(chol) - WX @ C @ WX.T
            PK = P @ K
            fisher = .5 * torch.einsum('kij,lji->kl', PK, PK)
            hchol = torch.linalg.cholesky(phi.detach().exp()[:, None] * fisher * phi.detach().exp()[None, :])
        step = torch.cholesky_solve(grad[:, None], hchol)[:, 0]
        step = step * (5. / max(5., float(step.abs().max())))
        phi = phi.detach()
        for _ in range(50):
            trial = phi - step
            try:
                new_value = loss(trial)
                accepted = bool(torch.isfinite(new_value) & (new_value <= value.detach() + 1e-13*value.detach().abs()))
            except torch.linalg.LinAlgError:
                accepted = False
            if accepted:
                phi, last_step = trial, float(step.abs().max())
                boundary = (phi[1:] - phi[0]).exp() < 1e-10
                if boundary.any():
                    raise ValueError(f'boundary estimate for grouping {int(boundary.nonzero()[0])}')
                break
            step = step / 2
        else:
            if norm <= 1e-8 * max(1, n-p):
                break
            raise RuntimeError(f'REML line search failed; last gradient norm {norm}')
    else:
        raise RuntimeError(f'REML exceeded 200 iterations; last gradient norm {norm}')
    variance = phi.detach().exp()
    ll, beta, C, WX, chol = fit(variance)
    P = torch.cholesky_inverse(chol) - WX @ C @ WX.T
    PK, u = P @ K, P @ y
    Ku = K @ u
    H = -.5 * torch.einsum('kij,lji->kl', PK, PK) + Ku @ P @ Ku.T
    T = WX @ C
    cov_grad = T.T @ K @ T
    g = cov_grad.diagonal(dim1=-2, dim2=-1).T
    variance_cov = torch.linalg.inv(H)
    order = list(range(1, len(K))) + [0]
    se = C.diag().sqrt()
    df = 2*C.diag().square() / (g * torch.linalg.solve(H, g.T).T).sum(1)
    return dict(coef=beta, se=se, df=df, t=beta/se, variance=torch.cat((variance[1:], variance[:1])),
                loglik=ll, iterations=iteration, cov=C, cov_grad=cov_grad[order],
                variance_cov=variance_cov[order][:, order])


def predict_least_squares(fit: dict[str, torch.Tensor | int], X0: torch.Tensor, *, level: float = 0.95) -> dict[str, torch.Tensor]:
    """Single-response unweighted OLS predictions and intervals (section 139)."""
    if not 0.5 <= level < 1:
        raise ValueError('require 0.5 <= level < 1')
    if fit['coef'].ndim != 1:
        raise ValueError('require a single-response fit')
    w = torch.linalg.solve_triangular(fit['qr_r'].mT, X0.mT, upper=False)
    mean, se = X0 @ fit['coef'], (fit['sigma2'] * w.square().sum(0)).sqrt()
    lo, hi = X0.new_tensor(0.), X0.new_tensor(1.)
    while _f_survival(hi.square(), 1, fit['df_resid']) > 1-level:
        hi = 2*hi
    for _ in range(200):
        mid = (lo+hi)/2
        if mid == lo or mid == hi:
            break
        if _f_survival(mid.square(), 1, fit['df_resid']) > 1-level:
            lo = mid
        else:
            hi = mid
    t = (lo+hi)/2
    ci, pi = t*se, t*(se.square()+fit['sigma2']).sqrt()
    return dict(fit=mean, se=se, ci=torch.stack((mean-ci, mean+ci), -1),
                pi=torch.stack((mean-pi, mean+pi), -1), t=t)


def _t_survival(t, nu):
    """Two-sided real-df t survival via the shared F tail (§154)."""
    return _f_survival(t*t, 1, nu)


def predict_reml(fit: dict[str, torch.Tensor | int], X0: torch.Tensor, *, level: float = 0.95) -> dict[str, torch.Tensor]:
    """Population REML predictions with Satterthwaite confidence intervals (§146–§147)."""
    if not 0.5 <= level < 1:
        raise ValueError('require 0.5 <= level < 1')
    mean, q = X0 @ fit['coef'], (X0 @ fit['cov'] * X0).sum(1)
    g = torch.einsum('mi,kij,mj->mk', X0, fit['cov_grad'], X0)
    df = 2*q.square() / (g @ fit['variance_cov'] * g).sum(1)
    quantiles = []
    for nu in df:
        lo, hi = nu.new_tensor(0.), nu.new_tensor(1.)
        while _t_survival(hi, nu) > 1-level:
            hi = 2*hi
        for _ in range(200):
            mid = (lo+hi)/2
            if mid == lo or mid == hi:
                break
            if _t_survival(mid, nu) > 1-level:
                lo = mid
            else:
                hi = mid
        quantiles.append((lo+hi)/2)
    t, se = torch.stack(quantiles), q.sqrt()
    return dict(fit=mean, se=se, df=df, ci=torch.stack((mean-t*se, mean+t*se), -1), t=t)


def prediction_trace(fit: dict[str, torch.Tensor | int], rows: object, f0: torch.Tensor, j: int, grid: torch.Tensor, *, level: float = 0.95) -> dict[str, torch.Tensor]:
    """Vary factor j on grid, holding the other factors at f0."""
    F = f0.repeat(len(grid), 1)
    F[:, j] = grid
    return (predict_reml if 'cov_grad' in fit else predict_least_squares)(fit, rows(F), level=level)


def d_max(y: torch.Tensor, low: float, high: float, scale: float = 1.0) -> torch.Tensor:
    """Larger-is-better Derringer–Suich desirability (§140)."""
    if not low < high or not scale > 0:
        raise ValueError('require low < high and positive scale')
    return ((y-low)/(high-low)).clamp(0, 1).pow(scale)


def d_min(y: torch.Tensor, low: float, high: float, scale: float = 1.0) -> torch.Tensor:
    """Smaller-is-better Derringer–Suich desirability (§140)."""
    if not low < high or not scale > 0:
        raise ValueError('require low < high and positive scale')
    return ((y-high)/(low-high)).clamp(0, 1).pow(scale)


def d_target(y: torch.Tensor, low: float, target: float, high: float, low_scale: float = 1.0, high_scale: float = 1.0) -> torch.Tensor:
    """Target desirability, taking the lower piece at the target (§140)."""
    if not low < target < high or not (low_scale > 0 and high_scale > 0):
        raise ValueError('require low < target < high and positive scales')
    return torch.where(y <= target, ((y-low)/(target-low)).clamp(0, 1).pow(low_scale),
                       ((y-high)/(target-high)).clamp(0, 1).pow(high_scale))


def d_overall(*d: torch.Tensor) -> torch.Tensor:
    """Geometric mean of equal-shape individual desirabilities (§140)."""
    return torch.stack(d).prod(0).pow(1/len(d))


def maximize_desirability(overall: object, lower: torch.Tensor, upper: torch.Tensor, *, starts: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """CPU float64 multistart BFGS with weak Wolfe bisection (§140–§141).

    Nonsmooth convergence is observed, with no global-optimality guarantee.
    """
    if not (lower < upper).all():
        raise ValueError('require lower < upper')
    k = len(lower)
    c, h = (upper+lower)/2, (upper-lower)/2
    if starts is None:
        grid = (torch.arange(5, dtype=lower.dtype, device=lower.device)+.5)/5
        starts = lower+(upper-lower)*torch.cartesian_prod(*([grid]*k)).reshape(-1, k)
    if not ((starts >= lower) & (starts <= upper)).all():
        raise ValueError('starts must lie inside the box')
    points, values, iterations = [], [], []

    def evaluate(z):
        z = z.detach().requires_grad_()
        f = -overall((c+h*z.sin())[None, :])[0]
        # Do not use the undefined geometric-mean gradient at zero.
        g = torch.zeros_like(z) if f == 0 else torch.autograd.grad(f, z)[0]
        return f.detach(), g.detach()

    eye = torch.eye(k, dtype=lower.dtype, device=lower.device)
    for x0 in starts:
        z = ((x0-c)/h).clamp(-1, 1).asin()
        H, steps = eye.clone(), 0
        f, g = evaluate(z)
        for _ in range(500):
            if f == 0 or not torch.isfinite(g).all() or (g == 0).all():
                break
            p = -H@g
            if g@p >= 0:
                H, p = eye.clone(), -g
            slope = g@p
            alpha, beta, t = 0., float('inf'), 1.
            for _ in range(60):
                trial = z+t*p
                ft, gt = evaluate(trial)
                if ft > f+1e-4*t*slope:
                    beta = t
                elif gt@p < .9*slope:
                    alpha = t
                else:
                    break
                t = (alpha+beta)/2 if beta < float('inf') else 2*alpha
            else:
                break
            s, y = trial-z, gt-g
            sy = s@y
            if sy > 0:
                A = eye-torch.outer(s, y)/sy
                H = A@H@A.T+torch.outer(s, s)/sy
            z, f, g = trial, ft, gt
            steps += 1
        points.append(c+h*z.sin())
        values.append(-f)
        iterations.append(steps)
    all_values = torch.stack(values)
    best = all_values.argmax()
    return dict(x=torch.stack(points)[best], value=all_values[best], values=all_values,
                iterations=torch.tensor(iterations, dtype=torch.int64))


def intrablock_analysis(y: torch.Tensor, design: torch.Tensor, v: int) -> dict[str, torch.Tensor | int]:
    """Compute intrablock ANOVA and block-adjusted treatment effects (John & Williams 1995 §2.2)."""
    if isinstance(v, bool) or not isinstance(v, int) or v < 2:
        raise ValueError("v must be an integer >= 2")
    if y.dtype != torch.float64 or design.dtype != torch.int64 or y.ndim != 2 or y.shape != design.shape:
        raise ValueError("y (float64) and design (int64) must be 2-D tensors with matching shapes")
    b, k = design.shape
    if b < 1 or k < 2 or bool((design < 0).any()) or bool((design >= v).any()):
        raise ValueError("design must have b >= 1, k >= 2, and entries in 0..v-1")
    N = torch.nn.functional.one_hot(design, num_classes=v).sum(dim=1).T.to(torch.float64)
    r = N.sum(dim=1)
    if bool((r == 0).any()):
        raise ValueError("every treatment must occur at least once")
    C = torch.diag(r) - (N @ N.T) / float(k)
    if torch.linalg.eigvalsh(C)[1].item() <= 1e-10:
        raise ValueError("design must be connected")
    T = torch.zeros(v, dtype=torch.float64, device=y.device).scatter_add_(0, design.reshape(-1), y.reshape(-1))
    B, G, n = y.sum(dim=1), y.sum(), b * k
    Q = T - (N @ B) / float(k)
    effects = torch.linalg.pinv(C) @ Q
    ss_treatments = effects @ Q
    ss_blocks = B.square().sum() / float(k) - G.square() / float(n)
    ss_error = ((y - y.mean()).square().sum() - ss_blocks - ss_treatments).clamp_min(0.0)
    df_treatments, df_blocks, df_error = v - 1, b - 1, n - b - v + 1
    F = (ss_treatments / df_treatments) / (ss_error / df_error)
    return {
        "effects": effects, "adjusted_totals": Q, "C": C,
        "ss_treatments": ss_treatments, "ss_blocks": ss_blocks, "ss_error": ss_error,
        "df_treatments": df_treatments, "df_blocks": df_blocks, "df_error": df_error,
        "F": F, "p_value": _f_survival(F, df_treatments, df_error),
    }
