"""Tests for §256 gaussian_evsi (P13 W82, #1783)."""

from __future__ import annotations

import math

import torch

from torchoed import gaussian_evsi


def _mc_evsi_definition(
    X: torch.Tensor, mu0: torch.Tensor, Sigma0: torch.Tensor, noise_std: float,
    alpha: torch.Tensor, beta: torch.Tensor, n_draws: int, seed: int,
) -> tuple[float, float]:
    g = torch.Generator().manual_seed(seed)
    n, p = X.shape
    L0 = torch.linalg.cholesky(Sigma0)
    theta = mu0 + torch.randn((n_draws, p), generator=g, dtype=torch.float64) @ L0.T
    y = theta @ X.T + noise_std * torch.randn((n_draws, n), generator=g, dtype=torch.float64)
    K = X @ Sigma0 @ X.T + (noise_std ** 2) * torch.eye(n, dtype=torch.float64)
    u = torch.linalg.solve(K, (y - mu0 @ X.T).T)
    m = mu0 + (Sigma0 @ X.T @ u).T
    vals = (alpha + m @ beta.T).amax(dim=1) - (alpha + beta @ mu0).amax(dim=0)
    return float(vals.mean().item()), float(vals.std(unbiased=True).item() / math.sqrt(n_draws))


def test_oracle_256e() -> None:
    mu0 = torch.zeros(2, dtype=torch.float64)
    Sigma0 = torch.eye(2, dtype=torch.float64)
    alpha = torch.tensor([0.0, 0.1], dtype=torch.float64)
    beta = torch.eye(2, dtype=torch.float64)

    for d_val, exp_g, exp_dg in (
        (0.0, 0.234911047498148480, -0.279287901697234236),
        (math.pi / 8.0, 0.107851573979573805, -0.356203080212917998),
    ):
        d = torch.tensor(d_val, dtype=torch.float64, requires_grad=True)
        X = torch.stack((torch.cos(d), torch.sin(d))).unsqueeze(0)
        res = gaussian_evsi(X, mu0, Sigma0, 1.0, alpha, beta)
        gross = res["gross"][0]
        (dg,) = torch.autograd.grad(gross, d)
        assert abs(float(gross.item()) - exp_g) <= 1e-13 * abs(exp_g)
        assert abs(float(dg.item()) - exp_dg) <= 1e-10 * abs(exp_dg)
        assert float(res["stderr"][0].item()) == 0.0 and float(res["bias_bound"][0].item()) == 0.0

    d_zero = torch.tensor(math.pi / 4.0, dtype=torch.float64, requires_grad=True)
    X_zero = torch.stack((torch.cos(d_zero), torch.sin(d_zero))).unsqueeze(0)
    gross_zero = gaussian_evsi(X_zero, mu0, Sigma0, 1.0, alpha, beta)["gross"][0]
    (dg_zero,) = torch.autograd.grad(gross_zero, d_zero)
    assert float(gross_zero.item()) == 0.0
    assert torch.isfinite(dg_zero) and float(dg_zero.item()) == 0.0


def test_independent_mc_oracle_j2() -> None:
    g = torch.Generator().manual_seed(2560)
    for idx in range(5):
        p = int(torch.randint(1, 4, (1,), generator=g).item())
        n = int(torch.randint(1, 5, (1,), generator=g).item())
        A = torch.randn((p, p), generator=g, dtype=torch.float64)
        Sigma0 = A @ A.T + 0.1 * torch.eye(p, dtype=torch.float64)
        mu0 = torch.randn(p, generator=g, dtype=torch.float64)
        X = torch.randn((n, p), generator=g, dtype=torch.float64)
        sigma = float(0.4 + torch.rand((), generator=g, dtype=torch.float64).item())
        alpha = torch.randn(2, generator=g, dtype=torch.float64)
        beta = torch.randn((2, p), generator=g, dtype=torch.float64)

        exact = float(gaussian_evsi(X, mu0, Sigma0, sigma, alpha, beta)["gross"][0].item())
        mc_mean, mc_se = _mc_evsi_definition(X, mu0, Sigma0, sigma, alpha, beta, 200_000, 25600 + idx)
        assert abs(exact - mc_mean) <= 4.0 * mc_se


def test_j3_and_smoothing() -> None:
    g = torch.Generator().manual_seed(2561)
    p, n, J = 3, 4, 3
    A = torch.randn((p, p), generator=g, dtype=torch.float64)
    Sigma0 = A @ A.T + 0.1 * torch.eye(p, dtype=torch.float64)
    mu0 = torch.randn(p, generator=g, dtype=torch.float64)
    X = torch.randn((n, p), generator=g, dtype=torch.float64)
    sigma = 0.7
    alpha = torch.randn(J, generator=g, dtype=torch.float64)
    beta = torch.randn((J, p), generator=g, dtype=torch.float64)

    plain = gaussian_evsi(X, mu0, Sigma0, sigma, alpha, beta, samples=200_000, generator=torch.Generator().manual_seed(2562))
    mc_mean, mc_se = _mc_evsi_definition(X, mu0, Sigma0, sigma, alpha, beta, 200_000, 2563)
    se_comb = math.hypot(float(plain["stderr"][0].item()), mc_se)
    assert abs(float(plain["gross"][0].item()) - mc_mean) <= 4.0 * se_comb

    tau = 0.05
    smooth = gaussian_evsi(X, mu0, Sigma0, sigma, alpha, beta, tau=tau, samples=200_000, generator=torch.Generator().manual_seed(2564))
    se_sm = math.hypot(float(plain["stderr"][0].item()), float(smooth["stderr"][0].item()))
    assert abs(float(smooth["bias_bound"][0].item()) - tau * math.log(J)) <= 1e-15
    assert abs(float(smooth["gross"][0].item()) - float(plain["gross"][0].item())) <= tau * math.log(J) + 4.0 * se_sm

    X_grad = X.clone().requires_grad_(True)
    res_g = gaussian_evsi(X_grad, mu0, Sigma0, sigma, alpha, beta, tau=tau, samples=2000, generator=torch.Generator().manual_seed(2565))
    (dX,) = torch.autograd.grad(res_g["gross"][0], X_grad)
    eps = 1e-6
    X_p, X_m = X.clone(), X.clone()
    X_p[0, 0] += eps
    X_m[0, 0] -= eps
    gp = float(gaussian_evsi(X_p, mu0, Sigma0, sigma, alpha, beta, tau=tau, samples=2000, generator=torch.Generator().manual_seed(2565))["gross"][0].item())
    gm = float(gaussian_evsi(X_m, mu0, Sigma0, sigma, alpha, beta, tau=tau, samples=2000, generator=torch.Generator().manual_seed(2565))["gross"][0].item())
    assert abs(float(dX[0, 0].item()) - (gp - gm) / (2.0 * eps)) <= 1e-6
