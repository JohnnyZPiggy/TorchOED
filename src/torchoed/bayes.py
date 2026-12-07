"""Bayesian experimental design utilities."""
from collections.abc import Callable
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


_LL = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def nmc_eig(
    log_likelihood: _LL, theta: torch.Tensor, y: torch.Tensor, theta_inner: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Nested Monte Carlo EIG estimator in nats (Ryan 2003; Rainforth et al. 2018).

    For finite M the expectation is >= true EIG (upward bias decreasing in M);
    `se` is the outer-sample Monte Carlo standard error only.
    """
    N, p = theta.shape
    M = theta_inner.shape[-2]
    outer = log_likelihood(y, theta[:, None, :])[:, 0]
    inner = log_likelihood(y, theta_inner.expand(N, M, p))
    terms = outer - (torch.logsumexp(inner, dim=1) - inner.new_tensor(M).log())
    return {"eig": terms.mean(), "se": terms.std() / (N**0.5)}


def pce_eig(
    log_likelihood: _LL, theta: torch.Tensor, y: torch.Tensor, theta_contrast: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Prior contrastive EIG lower bound in nats (Foster et al. 2019, 2020).

    The expectation is <= true EIG (downward bias decreasing in L) and every
    term is <= log(L + 1); `se` is the outer-sample MC standard error only.
    """
    N, p = theta.shape
    L = theta_contrast.shape[-2]
    outer = log_likelihood(y, theta[:, None, :])[:, 0]
    inner = log_likelihood(y, theta_contrast.expand(N, L, p))
    terms = outer - (torch.logsumexp(torch.cat([outer[:, None], inner], dim=1), dim=1) - inner.new_tensor(L + 1).log())
    return {"eig": terms.mean(), "se": terms.std() / (N**0.5)}
