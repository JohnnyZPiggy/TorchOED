"""Finite-scenario maximin certificate evaluation (P3 gate §161)."""
import torch

from ..criteria import a_optimality, d_optimality, i_optimality
from ..operators.information import weighted_information


def _maximin_evaluate(F, weights, criterion, B, lam, local, bounds):
    K, _, p = F.shape
    values, sensitivities = [], []
    for j, X in enumerate(F):
        C = B[j] if criterion == "I" else torch.eye(p, dtype=F.dtype, device=F.device)
        M = weighted_information(X, weights)
        H = torch.cholesky_inverse(torch.linalg.cholesky(M))
        values.append(d_optimality(M) if criterion == "D" else
                      -a_optimality(M) if criterion == "A" else -i_optimality(M, C))
        R = X @ H
        sensitivities.append((X*R).sum(1) if criterion == "D" else (R*(R@C)).sum(1))
    values = torch.stack(values)
    sensitivity = torch.stack(sensitivities)
    if criterion == "D":
        low = ((values-local+p*bounds.log())/p).min()
        high = (lam*(values-local)/p).sum() + ((lam[:, None]*sensitivity/p).sum(0).max()).log()
        worst, ratio = low.exp(), (low-high).exp()
    else:
        T = (values/(bounds*local)).max()
        cost = (lam*values/local).sum()
        S = (lam[:, None]*sensitivity/local[:, None]).sum(0).max()
        worst, ratio = 1/T, cost.square()/S/T
    return sensitivity, dict(worst_efficiency_lower=float(worst), ratio_bound=float(ratio),
                scenario_values=values, local_values=local, local_bounds=bounds, lam=lam)
