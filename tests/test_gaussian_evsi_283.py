"""Tests for P13 gate §283 deterministic Gaussian EVSI (J >= 3, p <= 2) (#1987)."""
import math
import torch
from torchoed.criteria import gaussian_evsi

D = torch.float64


def test_oracle_283d_pricing_three_actions():
    mu0 = torch.tensor([10.0, -1.2], dtype=D)
    sig0 = torch.diag(torch.tensor([4.0, 0.25], dtype=D))
    alpha = torch.zeros(3, dtype=D)
    beta = torch.tensor([[2.0, 6.0], [3.0, 12.0], [4.0, 20.0]], dtype=D)
    xs = torch.tensor([[1.0, 5.0, 5.0, 5.0], [1.0, 1.0, 5.0, 5.0]], dtype=D)
    X = torch.stack((torch.ones_like(xs), xs), dim=-1)
    res = gaussian_evsi(X, mu0, sig0, 1.0, alpha, beta)
    assert torch.all(res["stderr"] == 0.0)
    for i, ref in enumerate((1.9712869056085, 1.9489305942399)):
        g, b = float(res["gross"][i].item()), float(res["bias_bound"][i].item())
        assert b <= 1e-9
        assert abs(g - ref) <= b + 1e-12


def test_sanity_283c_1d_and_2d():
    # p = 1: X = [[1]], sig0 = [[2]], noise_std = 1 -> S = 4/3; scale beta by sqrt(3/4) so b = [-1, 0, 1]
    s1 = math.sqrt(3.0 / 4.0)
    r1 = gaussian_evsi(torch.ones((1, 1), dtype=D), torch.zeros(1, dtype=D), torch.tensor([[2.0]], dtype=D),
                       1.0, torch.zeros(3, dtype=D), torch.tensor([[-s1], [0.0], [s1]], dtype=D))
    assert abs(float(r1["gross"][0].item()) - math.sqrt(2.0 / math.pi)) <= 1e-10
    assert float(r1["bias_bound"][0].item()) == 0.0
    # p = 2: X = I_2, sig0 = 2 I_2, noise_std = 1 -> S = (4/3) I_2; scale beta by sqrt(3/4) -> b = +-e1, +-e2
    beta2 = s1 * torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=D)
    r2 = gaussian_evsi(torch.eye(2, dtype=D), torch.zeros(2, dtype=D), 2.0 * torch.eye(2, dtype=D),
                       1.0, torch.zeros(4, dtype=D), beta2)
    assert abs(float(r2["gross"][0].item()) - 2.0 / math.sqrt(math.pi)) <= 1e-10
    assert float(r2["bias_bound"][0].item()) <= 1e-9


def test_agreement_with_mc_random_2d():
    g = torch.Generator().manual_seed(283)
    for idx, J in enumerate((3, 5, 8)):
        X = torch.randn((4, 2), dtype=D, generator=g)
        mu0 = torch.randn(2, dtype=D, generator=g)
        A = torch.randn((2, 2), dtype=D, generator=g)
        sig0 = A @ A.T + 0.5 * torch.eye(2, dtype=D)
        alpha = torch.randn(J, dtype=D, generator=g)
        beta = torch.randn((J, 2), dtype=D, generator=g)
        if idx == 1:
            beta[1] = beta[0]
            alpha[1] = alpha[0]
        if idx == 2:
            alpha[-1] = alpha[:-1].min() - 100.0
            beta[-1] = beta[0]
        det = gaussian_evsi(X, mu0, sig0, 0.7, alpha, beta)
        mc = gaussian_evsi(X, mu0, sig0, 0.7, alpha, beta, samples=1_000_000,
                           generator=torch.Generator().manual_seed(1000 + idx))
        assert abs(float(det["gross"][0].item()) - float(mc["gross"][0].item())) <= 4.0 * float(mc["stderr"][0].item())


def test_1d_parallel_lines_against_trapezoid_oracle():
    X = torch.tensor([[1.0], [2.0]], dtype=D)
    mu0, sig0 = torch.tensor([0.3], dtype=D), torch.tensor([[1.5]], dtype=D)
    alpha = torch.tensor([-0.5, 0.2, 0.8, -0.1], dtype=D)
    beta = torch.tensor([[-1.2], [0.5], [0.5], [1.7]], dtype=D)
    res = gaussian_evsi(X, mu0, sig0, 0.8, alpha, beta)
    # Direct preposterior variance S = A^T K^{-1} A
    A = sig0 @ X.T
    S = float((A @ torch.linalg.solve(X @ A + 0.64 * torch.eye(2, dtype=D), A.T)).item())
    a, b = alpha + beta[:, 0] * mu0[0], beta[:, 0] * math.sqrt(S)
    z = torch.linspace(-10.0, 10.0, 200_001, dtype=D)
    phi = (-0.5 * z.square()).exp() / math.sqrt(2.0 * math.pi)
    ref = float(torch.trapezoid((a[:, None] + b[:, None] * z[None, :]).amax(dim=0) * phi, z).item() - a.amax().item())
    assert abs(float(res["gross"][0].item()) - ref) <= 1e-8
