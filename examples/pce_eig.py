"""Prior contrastive (PCE) and nested MC (NMC) EIG vs linear-Gaussian EIG."""
import math
import torch
from torchoed import linear_gaussian_eig, nmc_eig, pce_eig


def main():
    X = torch.tensor([[1.0, -1.0], [1.0, 1.0]], dtype=torch.float64)
    exact = float(linear_gaussian_eig(X, torch.eye(2, dtype=torch.float64)))
    g = torch.Generator().manual_seed(0)
    theta = torch.randn(2000, 2, generator=g, dtype=torch.float64)
    y = theta @ X.T + torch.randn(2000, 2, generator=g, dtype=torch.float64)
    ll = lambda y_, th: -0.5 * ((y_[:, None, :] - th @ X.T) ** 2 + math.log(2.0 * math.pi)).sum(-1)
    print(f"exact linear_gaussian_eig = {exact:.6f}")
    for L in (10, 100, 1000):
        th_c = torch.randn(L, 2, generator=g, dtype=torch.float64)
        pce = pce_eig(ll, theta, y, th_c)
        nmc = nmc_eig(ll, theta, y, th_c)
        print(f"L={L:4d}: pce = {float(pce['eig']):.6f} +/- {float(pce['se']):.6f} | nmc = {float(nmc['eig']):.6f} +/- {float(nmc['se']):.6f}")


if __name__ == "__main__":
    main()
