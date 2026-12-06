"""Closed-form Bayesian experimental design utilities."""
import torch


def linear_gaussian_eig(
    X: torch.Tensor, prior_covariance: torch.Tensor, noise_sd: float = 1.0
) -> torch.Tensor:
    """Expected information gain of y = X θ + ε, θ ~ N(μ, Σ), ε ~ N(0, noise_sd² I), in nats."""
    L = torch.linalg.cholesky(prior_covariance.to(dtype=X.dtype, device=X.device))
    XL = X @ L
    eye = torch.eye(X.shape[-1], dtype=X.dtype, device=X.device)
    return torch.linalg.slogdet(eye + (XL.mT @ XL) / (noise_sd**2)).logabsdet / 2


def greedy_eig_design(
    F: torch.Tensor, prior_covariance: torch.Tensor, n: int, noise_sd: float = 1.0
) -> dict[str, torch.Tensor]:
    """Greedy sequential selection of n candidate rows of F maximizing linear-Gaussian EIG."""
    S = prior_covariance.to(dtype=F.dtype, device=F.device).clone()
    var = noise_sd**2
    ids = torch.empty(n, dtype=torch.long, device=F.device)
    gains = torch.empty(n, dtype=F.dtype, device=F.device)
    for t in range(n):
        FS = F @ S
        q = (FS * F).sum(dim=-1)
        idx = torch.argmax(q)
        qt = q[idx]
        ids[t] = idx
        gains[t] = 0.5 * torch.log1p(qt / var)
        sf = FS[idx]
        S = S - torch.outer(sf, sf) / (var + qt)
        S = 0.5 * (S + S.mT)
    return {"ids": ids, "gains": gains, "eig": gains.sum()}
