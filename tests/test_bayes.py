from itertools import product
import math
from pathlib import Path
import runpy
import torch
from torchoed import greedy_eig_design, linear_gaussian_eig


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


def test_greedy_eig_hand_case():
    eye = torch.eye(2, dtype=torch.float64)
    res = greedy_eig_design(eye, eye, 2, noise_sd=1.0)
    assert res["ids"].tolist() == [0, 1]
    assert torch.allclose(res["gains"], torch.full((2,), math.log(2.0) / 2, dtype=torch.float64), atol=1e-12, rtol=0)
    assert torch.allclose(res["eig"], torch.tensor(math.log(2.0), dtype=torch.float64), atol=1e-12, rtol=0)


def test_greedy_eig_bruteforce_oracle():
    g = torch.Generator().manual_seed(0)
    F = torch.randn(6, 3, generator=g, dtype=torch.float64)
    A = torch.randn(3, 3, generator=g, dtype=torch.float64)
    sigma = A.T @ A + torch.eye(3, dtype=torch.float64)
    res = greedy_eig_design(F, sigma, 5, noise_sd=0.7)
    ids = res["ids"].tolist()
    assert torch.allclose(res["eig"], linear_gaussian_eig(F[res["ids"]], sigma, 0.7), atol=1e-12, rtol=0)
    for t in range(5):
        prefix = ids[:t]
        scores = torch.stack([linear_gaussian_eig(F[prefix + [i]], sigma, 0.7) for i in range(len(F))])
        chosen = linear_gaussian_eig(F[prefix + [ids[t]]], sigma, 0.7)
        assert torch.allclose(chosen, scores.max(), atol=1e-12, rtol=0)


def test_greedy_eig_example():
    example = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/greedy_eig_design.py"), run_name="example")
    hand, grid = example["main"]()
    assert hand["ids"].tolist() == [0, 1]
    assert torch.allclose(hand["eig"], torch.tensor(math.log(2.0), dtype=torch.float64), atol=1e-12, rtol=0)
    assert len(grid["ids"]) == 4 and float(grid["eig"]) > 0.0
