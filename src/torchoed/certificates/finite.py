"""Finite-candidate dual efficiency floors for exact designs (equivalence-theorem bounds)."""
import torch


def _mixed_precision_certificate(F: torch.Tensor, M_hat: torch.Tensor, c: float) -> dict[str, float]:
    """§246 assembly-error certificate with float64 evaluation up to rounding."""
    L, info = torch.linalg.cholesky_ex(M_hat)
    p = L.shape[0]
    eta_bar = float("inf")
    if c < 1 and int(info) == 0:
        inverse_L = torch.linalg.solve_triangular(L, torch.eye(p, dtype=L.dtype, device=L.device), upper=False)
        z = (M_hat.diagonal() / (1 - c)).sqrt()
        eta_bar = float(c * (inverse_L.abs() @ z).square().sum())
    if not eta_bar < 1:
        return dict(eta_bar=eta_bar, d_efficiency_bound=0., a_efficiency_bound=0.,
                    logdet_lower=-float("inf"), logdet_upper=float("inf"))

    whitened = torch.linalg.solve_triangular(L, F.mT, upper=False)
    d_hat = whitened.square().sum(dim=0)
    solved = torch.linalg.solve_triangular(L.mT, whitened, upper=True)
    min_eigenvalue = torch.linalg.eigvalsh(M_hat)[0]
    r = solved.norm(dim=0) + (eta_bar / (1 - eta_bar)) * (d_hat / min_eigenvalue).sqrt()
    trace_inverse = float(inverse_L.square().sum())
    logdet = float(2 * L.diagonal().log().sum())
    return dict(
        eta_bar=eta_bar,
        d_efficiency_bound=min(1., p * (1 - eta_bar) / float(d_hat.max())),
        a_efficiency_bound=min(1., trace_inverse / ((1 + eta_bar) * float(r.square().max()))),
        logdet_lower=logdet + p * float(L.new_tensor(-eta_bar).log1p()),
        logdet_upper=logdet + p * float(L.new_tensor(eta_bar).log1p()),
    )


def _dual_floor(F, M, n, criterion, current):
    if isinstance(criterion, tuple):
        models, weights = criterion
        def terms(matrix):
            value, scores = 0., F.new_zeros(len(F))
            for cols, weight in zip(models, weights):
                X = F[:, cols]
                Mk = matrix[cols][:, cols]
                value += weight/len(cols)*torch.linalg.slogdet(Mk).logabsdet
                scores += weight/len(cols)*(X*torch.linalg.solve(Mk, X.T).T).sum(1)
            return value, scores
        own, sensitivity = terms(M/n)
        best = max(current, float(1/sensitivity.max()))
        w = F.new_full((len(F),), 1/len(F))
        for _ in range(1000):
            value, scores = terms(F.T@(w[:, None]*F))
            ratio = 1/scores.max()
            best = max(best, float((own-value).exp()*ratio))
            if ratio >= 1-1e-4: break
            w = w*scores; w = w/w.sum()
        return best
    if isinstance(criterion, dict):
        if len(active := {k: v for k, v in criterion.items() if v}) == 1:
            return _dual_floor(F, M, n, next(iter(active)), current)
        m, p = F.shape
        w = F.new_full((m,), 1/m)
        moments = {k: torch.eye(p, dtype=F.dtype, device=F.device) if k == "A" else F.T@F/m
                   for k in active if k != "D"}
        def value(matrix):
            return sum(v * (torch.linalg.slogdet(matrix).logabsdet/p if k == "D" else
                       -torch.trace(torch.linalg.solve(matrix, moments[k])).log()) for k, v in active.items())
        own, best = value(M/n), current
        for _ in range(1000):
            matrix = F.T@(w[:, None]*F)
            W = torch.linalg.inv(matrix)
            gradient = sum(v * (W/p if k == "D" else W@moments[k]@W/torch.trace(moments[k]@W))
                           for k, v in active.items())
            scores = (F*(F@gradient)).sum(1)
            ratio = 1/scores.max()
            best = max(best, float((own-value(matrix)).exp()*ratio))
            if ratio >= 1-1e-3: break
            w = w*scores; w = w/w.sum()
        return best
    m, p = F.shape
    w = F.new_full((m,),1/m)
    B = torch.eye(p,dtype=F.dtype,device=F.device) if criterion=='A' else F.mT@F/m
    R = torch.linalg.cholesky(B).mT if criterion=='I' else None
    own = torch.linalg.slogdet(M/n).logabsdet if criterion=='D' else n*torch.trace(torch.linalg.solve(M,B))
    best = current
    for iteration in range(1000):
        L, info = torch.linalg.cholesky_ex(F.mT@(w[:,None]*F))
        Z = torch.linalg.solve_triangular(L,F.mT,upper=False)
        if criterion=='D':
            scores = Z.square().sum(0)
            ratio = p/scores.max()
            floor = ((own-2*L.diagonal().log().sum())/p).exp()*ratio
            update = scores/p
        else:
            Y = torch.linalg.solve_triangular(L.mT,Z,upper=True)
            scores = (Y if criterion=='A' else R@Y).square().sum(0)
            phi = torch.trace(torch.cholesky_solve(B,L))
            ratio = phi/scores.max()
            floor = phi*ratio/own
            update = scores
        info_v, floor_v, ratio_v = torch.stack((info.to(F.dtype),floor,ratio)).tolist()
        if info_v:
            break
        best = max(best,floor_v)
        if ratio_v>=1-(1e-4 if criterion=='D' else 1e-3):
            break
        w = w*update
        w = w/w.sum()
    return best
