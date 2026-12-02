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


def _d_rank_update(F, H, d, a, b, alpha):
    for u, step in ((F[a], alpha), (F[b], -alpha)):
        v = H @ u
        delta = 1 + step * (u @ v)
        if delta < 1e-8:
            return None, d
        d = d - (step / delta) * (F @ v).square()
        H = H - (step / delta) * torch.outer(v, v)
    return H, d


def _ai_rank_update(F, B, state, receiver, donor, alpha):
    H, R, s, tau = state
    for u, delta in ((F[receiver], alpha), (F[donor], -alpha)):
        v = H @ u
        rho = 1 + delta * (u @ v)
        if rho < 1e-8:
            return None, R, s, tau
        k = delta / rho
        a, b, gamma = R @ u, R @ (B @ v), v @ B @ v
        H, R = H - k * torch.outer(v, v), R - k * torch.outer(a, v)
        s, tau = s - 2*k*a*b + k*k*gamma*a.square(), tau - k*gamma
    return H, R, s, tau


def approximate_design(F: torch.Tensor, criterion: str = "D", *,
                       B: torch.Tensor | None = None, tol: float = 1e-9,
                       max_iter: int = 100_000,
                       initial_weights: torch.Tensor | None = None) -> dict[str, torch.Tensor | float | int]:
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
    else:
        if (not isinstance(initial_weights, torch.Tensor) or initial_weights.dtype != F.dtype
                or initial_weights.device != F.device or initial_weights.shape != (len(F),)
                or not bool(torch.isfinite(initial_weights).all())
                or bool((initial_weights < 0).any()) or abs(float(initial_weights.sum()) - 1) > 1e-12):
            raise ValueError("initial_weights must match F and be finite nonnegative float64 (m,) summing to 1")
        initial_weights = initial_weights.clone()
        w = initial_weights.clone()
    iteration = 0
    H = None
    rank_updates = criterion == "D"
    ai_updates = criterion in ("A", "I") and F.device.type == "cuda"
    while True:
        support = (w > 0).nonzero().flatten()
        if iteration == 0:
            initial_support = support
        refresh = (not rank_updates and not ai_updates) or H is None or iteration % 50 == 0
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
                if initial_weights is None:
                    w.zero_()
                    w[initial_support] = 1 / p
                else:
                    w.copy_(initial_weights)
                H = None
                continue
        if criterion == "D" and not refresh:
            # Resolve competing candidates using the original Cholesky arithmetic.
            gap = 64 * torch.finfo(F.dtype).eps * s.abs().max()
            if ((s >= s.max() - gap).sum() > 1 or
                    (s[support] <= s[support].min() + gap).sum() > 1):
                H = None
                continue
        if beta >= 1 - tol or iteration == max_iter:
            if not refresh:
                # Only a fresh Cholesky evaluation may certify termination.
                H = None
                continue
            value = (d_optimality(M) if criterion == "D" else
                     a_optimality(M) if criterion == "A" else i_optimality(M, B))
            return dict(weights=w, value=value, efficiency_bound=beta, iterations=iteration)
        a, b = torch.stack((s.argmax(), support[s[support].argmin()])).tolist()
        if ai_updates:
            da, db, dab = F[a] @ R[a], F[b] @ R[b], F[a] @ R[b]
            z = R[a] @ R[b] if criterion == "A" else R[a] @ (B @ R[b])
        else:
            da, db = d[a], d[b]
            dab = F[a] @ (H @ F[b]) if criterion == "D" and not refresh else W[a] @ W[b]
        e1, e2 = da - db, (da * db - dab.square()).clamp_min(0)
        if criterion == "D":
            root = float(e1 / (2 * e2)) if e2 > 0 else float("inf")
        else:
            q = s[b] - s[a]
            c2 = s[a] * db + s[b] * da - 2 * (z if ai_updates else Gt[a] @ Gt[b]) * dab
            discriminant = c2.square() - (c2 * e1 + q * e2) * q
            denominator = c2 + discriminant.clamp_min(0).sqrt()
            root = float(-q / denominator) if discriminant >= 0 and denominator > 0 else float("inf")
        alpha = min(root, float(w[b]))
        w[a] += alpha
        w[b] -= alpha
        if rank_updates:
            H, d = _d_rank_update(F, H, d, a, b, alpha)
        elif ai_updates:
            H, R, s, tau = _ai_rank_update(F, C if criterion == "A" else B,
                                          (H, R, s, tau), a, b, alpha)
        iteration += 1
