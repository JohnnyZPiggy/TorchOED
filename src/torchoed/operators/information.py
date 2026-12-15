"""Homoscedastic linear information, with exact observation-event IDs."""
import torch

from .._validation import budget, floating


def _reject(invalid, reason):
    if bool(invalid.any()):
        where = (f" at batch index {invalid.nonzero()[0, 0].item()}"
                 if invalid.ndim else "")
        raise ValueError(reason + where)


def _features(F, max_elements):
    if not isinstance(F, torch.Tensor):
        raise TypeError("F must be a torch.Tensor")
    floating(F.dtype)
    if F.ndim not in (2, 3) or F.shape[-1] < 1 or (F.ndim == 3 and F.shape[0] == 0):
        raise ValueError("F must be (m,p) or (B,m,p), p>=1 and B>=1")
    budget(F.shape, max_elements)
    budget((*F.shape[:-2], F.shape[-1], F.shape[-1]), max_elements)
    _reject(~torch.isfinite(F).all(dim=(-2, -1)), "nonfinite F")


def _finite_output(M):
    _reject(~torch.isfinite(M).all(dim=(-2, -1)), "information overflow/nonfinite output")
    return M


def _exact_rows(F, ids, normalized=False, allow_repeats=False, max_elements=1_000_000):
    _features(F, max_elements)
    if type(normalized) is not bool or type(allow_repeats) is not bool:
        raise TypeError("normalized and allow_repeats must be bool")
    if not isinstance(ids, torch.Tensor) or ids.dtype != torch.int64:
        raise TypeError("ids must be an int64 torch.Tensor")
    if ids.device != F.device:
        raise ValueError("ids and F must have the same device")
    if ids.ndim != F.ndim - 1 or ids.shape[:-1] != F.shape[:-2]:
        raise ValueError("ids must match F exactly: (n,) or (B,n); no broadcasting")
    n = ids.shape[-1]
    budget((*ids.shape, F.shape[-1]), max_elements)
    if normalized and n == 0:
        raise ValueError("normalized information requires n>0")
    _reject(((ids < 0) | (ids >= F.shape[-2])).any(dim=-1), "ID out of range")
    if not allow_repeats:
        ordered = ids.sort(dim=-1).values
        _reject((ordered[..., 1:] == ordered[..., :-1]).any(dim=-1), "duplicate ID")
    if F.ndim == 2:
        return F[ids]
    return torch.gather(F, 1, ids[..., None].expand(-1, -1, F.shape[-1]))


def exact_information(F: torch.Tensor, ids: torch.Tensor, *, normalized: bool = False, allow_repeats: bool = False,
                      max_elements: int = 1_000_000) -> torch.Tensor:
    """Raw X.T@X, optionally divided by event count; never implicit repeats."""
    X = _exact_rows(F, ids, normalized, allow_repeats, max_elements)
    M = X.mT @ X
    return _finite_output(M / X.shape[-2] if normalized else M)


def _gram(F, w):
    return F.mT @ (w[..., None] * F)


def _gram_float32(F: torch.Tensor, w: torch.Tensor, chunk: int = 4096) -> tuple[torch.Tensor, float]:
    """§246 assembly bound for float32 inputs only; TF32 is not covered."""
    if type(chunk) is not int or chunk < 1:
        raise ValueError("chunk must be a positive integer")
    m, p = F.shape
    F32, w32 = F.float(), w.float()
    H = F.new_zeros((p, p), dtype=torch.float64)
    for rows, weights in zip(F32.split(chunk), w32.split(chunk)):
        H += (rows * weights[:, None]).mT @ rows
    b, k = min(m, chunk), (m + chunk - 1) // chunk
    units = torch.tensor([2**-24, 2**-53], dtype=torch.float64).log1p()
    c = float(((b + 4) * units[0] + (k - 1) * units[1]).expm1())
    return H.tril() + H.tril(-1).mT, c


def weighted_information(F: torch.Tensor, w: torch.Tensor, *, max_elements: int = 1_000_000) -> torch.Tensor:
    """Probability-weighted information, not sample counts; no dense diagonal."""
    _features(F, max_elements)
    if not isinstance(w, torch.Tensor):
        raise TypeError("w must be a torch.Tensor")
    if w.dtype != F.dtype or w.device != F.device:
        raise ValueError("w and F must have identical dtype and device")
    if w.shape != F.shape[:-1]:
        raise ValueError("w must match (m,) or (B,m); no broadcasting")
    _reject((~torch.isfinite(w) | (w < 0)).any(dim=-1), "weights must be finite and nonnegative")
    tolerance = 64 * torch.finfo(F.dtype).eps
    _reject((w.sum(dim=-1) - 1).abs() > tolerance, "weights must sum to 1")
    return _finite_output(_gram(F, w))


def _sensitivities_f32(F, M):
    """Float32 sensitivities with certified float64 intervals and decisions (§250)."""
    L = torch.linalg.cholesky(M)
    absolute_L = L.abs()
    p = L.shape[0]
    error = (p + 2) * 2**-53
    residual_gamma = error / (1 - error)
    error = (p + 1) * 2**-24
    square_gamma = error / (1 - error)
    error = (2 * p + 4) * 2**-53
    inflation_gamma = error / (1 - error)

    C = torch.zeros_like(L)
    for i in range(p):
        C[i, :i] = (absolute_L[i, :i] @ C[:i, :i]) / absolute_L[i, i]
        C[i, i] = absolute_L[i, i].reciprocal()
    C *= 1 + inflation_gamma
    factor_error = (M - L @ L.mT).abs() + residual_gamma * (M.abs() + absolute_L @ absolute_L.mT)
    delta = (C @ factor_error @ C.mT).sum(1).max() * (1 + inflation_gamma)

    float_L = L.float()
    d, lower, upper = (F.new_empty(F.shape[0]) for _ in range(3))
    for start in range(0, F.shape[0], 65_536):
        end = start + 65_536
        rows = F[start:end].mT
        float_z = torch.linalg.solve_triangular(float_L, rows.float(), upper=False)
        approximate = float_z.square().sum(0).double()
        z = float_z.double()
        absolute_z = z.abs()
        residual = (rows - L @ z).abs() + residual_gamma * (rows.abs() + absolute_L @ absolute_z)
        e = (C @ residual) * (1 + inflation_gamma)
        eta = ((2 * absolute_z * e + e.square() + square_gamma * z.square()).sum(0)
               * (1 + inflation_gamma))
        valid = torch.isfinite(approximate) & torch.isfinite(eta) & (delta < 1)
        d[start:end] = approximate
        lower[start:end] = torch.where(valid, ((approximate - eta) / (1 + delta)).clamp_min(0), 0.)
        upper[start:end] = torch.where(valid, (approximate + eta) / (1 - delta), float("inf"))

    upper_max, screen, efficiency = _sensitivity_decisions(upper, p, inflation_gamma)
    return dict(d=d, lower=lower, upper=upper, delta=delta, upper_max=upper_max,
                screen=screen, efficiency_lower=efficiency)


def _sensitivity_decisions(upper, p, inflation_gamma):
    upper_max = upper.max().clamp_min(p)
    epsilon = upper_max - p
    B = 1 + epsilon / 2 + (epsilon * (4 + epsilon - 4 / p)).sqrt() / 2
    threshold = (upper_max / B if p > 1 else upper_max.new_ones(())) * (1 - inflation_gamma)
    screen = (upper < threshold) & torch.isfinite(upper_max)
    return upper_max, screen, (p / upper_max) * (1 - inflation_gamma)


def _apriori_constants(L):
    p = L.shape[0]
    u, v = 2**-24, 2**-53
    gamma = (2*p+2)*u / (1-(2*p+2)*u)
    beta = u / (1-u)
    b = u + gamma*(1+u) + beta*(1+gamma)*(1+u)
    eye = torch.eye(p, dtype=L.dtype, device=L.device)
    X = torch.linalg.solve_triangular(L, eye, upper=False)
    g64 = (p+2)*v / (1-(p+2)*v)
    # Bound the inverse residual including rounding in the product X L.
    rho = ((eye-X@L).abs() + g64*(eye+X.abs()@L.abs())).sum(1).max()
    inflation = (2*p+4)*v / (1-(2*p+4)*v)
    rho = rho * (1+inflation)
    if not bool(rho < 1):
        inf = L.new_tensor(float("inf"))
        return inf, inf, inf, inf
    majorant = X.abs() + (rho/(1-rho))*X.abs().sum(1).max()
    K = (majorant@L.abs()).norm() * (1+inflation)
    e = b*K
    h = ((p+1)*v / (1-(p+1)*v))*K.square()
    g = (p+1)*u / (1-(p+1)*u)
    if not bool(h < 1):
        return K, e, h, L.new_tensor(float("inf"))
    hi = (2*e+e.square()+h+g-h*g)/((1-h)*(1-g))
    lo = (2*e-e.square()+h+g+h*g)/((1+h)*(1+g))
    C = torch.maximum(hi, torch.where(e < 1, lo, 1.))
    return K, e, h, C*(1+inflation)


def _sensitivities_f32_apriori(F, M):
    """§253 float32 sensitivities with an a-priori certified interval."""
    L = torch.linalg.cholesky(M)
    _, _, h, C = _apriori_constants(L)
    p = L.shape[0]
    u, v = 2**-24, 2**-53
    inflation = (2*p+4)*v / (1-(2*p+4)*v)
    inf = L.new_tensor(float("inf"), dtype=torch.float32)
    coefficient = torch.nextafter((C/(1-u)).float(), inf)
    factor = L.float()
    d, lower, upper = (F.new_empty(len(F), dtype=torch.float64) for _ in range(3))
    for start in range(0, len(F), 65_536):
        end = start + 65_536
        z = torch.linalg.solve_triangular(factor, F[start:end].float().mT, upper=False)
        q = z.square().sum(0)
        eta = coefficient*q
        valid = torch.isfinite(q) & torch.isfinite(eta) & (h < 1)
        lo = torch.nextafter(q-eta, -inf).clamp_min(0)
        hi = torch.nextafter(q+eta, inf)
        d[start:end] = q.double()
        lower[start:end] = torch.where(valid, lo, 0.).double()
        upper[start:end] = torch.where(valid, hi, inf).double()
    upper_max, screen, efficiency = _sensitivity_decisions(upper, p, inflation)
    return dict(d=d, lower=lower, upper=upper, delta=h, upper_max=upper_max,
                screen=screen, efficiency_lower=efficiency)


def _sensitivities_f32_a(F, M):
    """§276 float32 A sensitivities with an a-priori constant and trace bounds."""
    L = torch.linalg.cholesky(M)
    p = L.shape[0]
    u, v = 2**-24, 2**-53
    eye = torch.eye(p, dtype=L.dtype, device=L.device)
    V = torch.linalg.solve_triangular(L, eye, upper=False)
    H_inv = V.mT @ V
    W = L.abs() @ L.abs().mT
    K = float(H_inv.norm() * W.norm()) * (1.0 + 1e-10)
    h = (p + 1) * v / (1.0 - (p + 1) * v)
    gp = p * u / (1.0 - p * u)
    eta = u + (1.0 + u) * gp
    t = 2.0 * eta + eta * eta
    g = (p + 1) * u / (1.0 - (p + 1) * u)
    hk = h * K
    if hk < 1.0:
        delta = K * (h + t + u * (1.0 + t) / (1.0 - u)) / (1.0 - hk)
        lo = max(0.0, 1.0 - delta)
        C_A = max(1.0 - (lo * lo) / (1.0 + g), ((1.0 + delta) ** 2) / (1.0 - g) - 1.0)
        tr_H_inv = float(V.square().sum())
        trace_lower = tr_H_inv / (1.0 + hk)
        trace_upper = tr_H_inv / (1.0 - hk)
    else:
        C_A, trace_lower, trace_upper = float("inf"), 0.0, float("inf")
    L32 = L.float()
    a = F.new_empty(F.shape[0], dtype=torch.float64)
    for start in range(0, F.shape[0], 65_536):
        end = start + 65_536
        z = torch.linalg.solve_triangular(L32, F[start:end].float().mT, upper=False)
        x = torch.linalg.solve_triangular(L32.mT, z, upper=True)
        a[start:end] = x.square().sum(0).double()
    q_max = float(a.max())
    eff = min(1.0, max(0.0, trace_lower / ((1.0 + C_A) * q_max))) if C_A < float("inf") and 0.0 < q_max < float("inf") else 0.0
    return dict(a=a, coefficient=C_A, trace_lower=trace_lower, trace_upper=trace_upper, efficiency_lower=eff)
