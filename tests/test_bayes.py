from itertools import product
import torch
from torchoed import linear_gaussian_eig


def test_closed_forms():
    d1 = torch.tensor([[1.0, -1.0], [1.0, 1.0]], dtype=torch.float64)
    d2 = d1.repeat_interleave(2, dim=0)
    d3 = torch.tensor([[1.0, a, b] for a, b in product((-1.0, 1.0), repeat=2)], dtype=torch.float64)
    assert torch.allclose(linear_gaussian_eig(d1, torch.eye(2, dtype=torch.float64)), torch.tensor(1.0986122886681098, dtype=torch.float64), atol=1e-12, rtol=0)
    assert torch.allclose(linear_gaussian_eig(d2, torch.eye(2, dtype=torch.float64)), torch.tensor(1.6094379124341003, dtype=torch.float64), atol=1e-12, rtol=0)
    assert torch.allclose(linear_gaussian_eig(d3, torch.eye(3, dtype=torch.float64)), torch.tensor(2.4141568686511503, dtype=torch.float64), atol=1e-12, rtol=0)


def test_hand_case():
    X = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    sigma = torch.tensor([[2.0, 1.0], [1.0, 3.0]], dtype=torch.float64)
    got = linear_gaussian_eig(X, sigma, noise_sd=0.5)
    assert got.shape == ()
    assert torch.allclose(got, torch.tensor(2.1452297205741955, dtype=torch.float64), atol=1e-12, rtol=0)


def test_sylvester_oracle():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(4, 3, generator=g, dtype=torch.float64)
    A = torch.randn(3, 3, generator=g, dtype=torch.float64)
    sigma = A.T @ A + torch.eye(3, dtype=torch.float64)
    expected = torch.linalg.slogdet(torch.eye(4, dtype=torch.float64) + X @ sigma @ X.T / 0.49).logabsdet / 2
    assert torch.allclose(linear_gaussian_eig(X, sigma, noise_sd=0.7), expected, atol=1e-12, rtol=0)


def test_batched_designs():
    g = torch.Generator().manual_seed(1)
    X = torch.randn(2, 4, 3, generator=g, dtype=torch.float64)
    A = torch.randn(3, 3, generator=g, dtype=torch.float64)
    sigma = A.T @ A + torch.eye(3, dtype=torch.float64)
    got = linear_gaussian_eig(X, sigma, noise_sd=0.7)
    assert got.shape == (2,)
    expected = torch.stack([linear_gaussian_eig(X[0], sigma, noise_sd=0.7), linear_gaussian_eig(X[1], sigma, noise_sd=0.7)])
    assert torch.allclose(got, expected, atol=1e-12, rtol=0)
