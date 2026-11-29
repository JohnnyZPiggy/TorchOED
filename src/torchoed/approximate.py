"""Finite-candidate pairwise weight exchange with equivalence certificates."""
import torch

from .criteria import a_optimality, d_optimality, i_optimality


def efficient_rounding(w: torch.Tensor, n: int) -> dict[str, torch.Tensor | float]:
    """Round weights by §151; epsilon times the input certificate bounds efficiency."""
    if (not isinstance(w, torch.Tensor) or w.dtype != torch.float64 or w.ndim != 1
            or not bool(torch.isfinite(w).all()) or bool((w < 0).any())):
        raise ValueError("w must be finite nonnegative float64 (m,)")
    support = (w > 0).nonzero().flatten()
    if type(n) is not int or n < len(support) or not len(support):
        raise ValueError("n must be an integer >= the nonempty support size")
    weights = w[support]
    c = ((n - len(support) / 2) * weights).ceil().long()
    for _ in range(max(0, n - int(c.sum()))):
        c[(c / weights).argmin()] += 1
    for _ in range(max(0, int(c.sum()) - n)):
        c[((c - 1) / weights).argmax()] -= 1
    counts = torch.zeros_like(w, dtype=torch.int64)
    counts[support] = c
    return dict(counts=counts, ids=torch.repeat_interleave(
        torch.arange(len(w), device=w.device), counts), epsilon=float((c / (n * weights)).min()))


def approximate_design(F: torch.Tensor, criterion: str = "D", *,
                       B: torch.Tensor | None = None, tol: float = 1e-9,
                       max_iter: int = 100_000) -> dict[str, torch.Tensor | float | int]:
    """Return weights, public criterion value, efficiency bound and iterations.

    Uses P3_GATE §150 pairwise Frank–Wolfe and exact line searches. At
    max_iter the current design and its certificate are returned as-is.
    """
    if (not isinstance(F, torch.Tensor) or F.dtype != torch.float64
            or F.ndim != 2 or F.shape[1] < 2 or F.shape[0] < F.shape[1]
            or not bool(torch.isfinite(F).all())):
        raise ValueError("F must be finite float64 (m,p), m >= p >= 2")
    if criterion not in ("D", "A", "I") or not 0 <= tol < 1:
        raise ValueError("criterion must be D/A/I and 0 <= tol < 1")
    if type(max_iter) is not int or max_iter < 0:
        raise ValueError("max_iter must be a nonnegative integer")
    p = F.shape[1]
    if criterion == "I":
        if (B is None or B.dtype != F.dtype or B.device != F.device
                or B.shape != (p, p) or not torch.allclose(B, B.mT)):
            raise ValueError("I requires symmetric float64 B matching F")
        C = torch.linalg.cholesky(B)
    else:
        if B is not None:
            raise ValueError("B is only used for I")
        C = torch.eye(p, dtype=F.dtype, device=F.device)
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
    iteration = 0
    while True:
        support = (w > 0).nonzero().flatten()
        X = F[support]
        M = X.mT @ (w[support, None] * X)
        L = torch.linalg.cholesky(M)
        U = torch.linalg.solve_triangular(L, F.mT, upper=False)
        d = U.square().sum(0)
        if criterion == "D":
            s, tau = d, F.new_tensor(p)
        else:
            V = torch.linalg.solve_triangular(L, C, upper=False)
            G = V.mT @ U
            s, tau = G.square().sum(0), V.square().sum()
        beta = float(tau / s.max())
        if beta >= 1 - tol or iteration == max_iter:
            value = (d_optimality(M) if criterion == "D" else
                     a_optimality(M) if criterion == "A" else i_optimality(M, B))
            return dict(weights=w, value=value, efficiency_bound=beta, iterations=iteration)
        a, b = torch.stack((s.argmax(), support[s[support].argmin()])).tolist()
        dab = U[:, a] @ U[:, b]
        e1, e2 = d[a] - d[b], (d[a] * d[b] - dab.square()).clamp_min(0)
        if criterion == "D":
            root = float(e1 / (2 * e2)) if e2 > 0 else float("inf")
        else:
            q = s[b] - s[a]
            c2 = s[a] * d[b] + s[b] * d[a] - 2 * (G[:, a] @ G[:, b]) * dab
            discriminant = c2.square() - (c2 * e1 + q * e2) * q
            denominator = c2 + discriminant.clamp_min(0).sqrt()
            root = float(-q / denominator) if discriminant >= 0 and denominator > 0 else float("inf")
        alpha = min(root, float(w[b]))
        w[a] += alpha
        w[b] -= alpha
        iteration += 1
