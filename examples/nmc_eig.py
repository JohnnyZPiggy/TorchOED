"""Nested Monte Carlo EIG estimator vs closed-form linear-Gaussian EIG."""
import math
import torch
from torchoed import linear_gaussian_eig, nmc_eig


def main():
    X = torch.tensor([[1.0, -1.0], [1.0, 1.0]], dtype=torch.float64)
    exact = float(linear_gaussian_eig(X, torch.eye(2, dtype=torch.float64)))
    g = torch.Generator().manual_seed(0)
    theta = torch.randn(2000, 2, generator=g, dtype=torch.float64)
    y = theta @ X.T + torch.randn(2000, 2, generator=g, dtype=torch.float64)
    ll = lambda y_, th: -0.5 * ((y_[:, None, :] - th @ X.T) ** 2 + math.log(2.0 * math.pi)).sum(-1)
    print(f"exact linear_gaussian_eig = {exact:.6f}")
    for M in (10, 100, 1000):
        res = nmc_eig(ll, theta, y, torch.randn(M, 2, generator=g, dtype=torch.float64))
        print(f"M={M:4d}: eig = {float(res['eig']):.6f} +/- {float(res['se']):.6f}")


if __name__ == "__main__":
    main()
