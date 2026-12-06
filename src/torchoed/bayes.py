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
