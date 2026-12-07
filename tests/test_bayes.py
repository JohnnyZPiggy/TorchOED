from itertools import product
import math
from pathlib import Path
import runpy
import statistics
import torch
from torchoed import greedy_eig_design, linear_gaussian_eig, nmc_eig, pce_eig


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


def _scalar_gauss_ll(y, th):
    return -0.5 * ((y[:, None, :] - th) ** 2 + math.log(2.0 * math.pi)).sum(-1)


def test_nmc_eig_hand_oracle():
    theta = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    y = torch.tensor([[0.5], [-0.2]], dtype=torch.float64)
    theta_inner = torch.tensor([[-1.0], [0.0], [2.0]], dtype=torch.float64)
    got = nmc_eig(_scalar_gauss_ll, theta, y, theta_inner)
    c = -0.5 * math.log(2.0 * math.pi)
    terms = []
    for n in range(2):
        yn, tn = float(y[n, 0]), float(theta[n, 0])
        outer = c - 0.5 * (yn - tn) ** 2
        inner_vals = [c - 0.5 * (yn - float(theta_inner[m, 0])) ** 2 for m in range(3)]
        m_max = max(inner_vals)
        lse = m_max + math.log(sum(math.exp(v - m_max) for v in inner_vals))
        terms.append(outer - (lse - math.log(3)))
    assert torch.allclose(got["eig"], torch.tensor(sum(terms) / 2, dtype=torch.float64), atol=1e-12, rtol=0)
    assert torch.allclose(got["se"], torch.tensor(statistics.stdev(terms) / math.sqrt(2), dtype=torch.float64), atol=1e-12, rtol=0)


def test_nmc_eig_linear_gaussian_oracle():
    X = torch.tensor([[1.0, -1.0], [1.0, 1.0]], dtype=torch.float64)
    g = torch.Generator().manual_seed(0)
    theta = torch.randn(5000, 2, generator=g, dtype=torch.float64)
    y = theta @ X.T + torch.randn(5000, 2, generator=g, dtype=torch.float64)
    theta_inner = torch.randn(1000, 2, generator=g, dtype=torch.float64)
    ll = lambda y_, th: -0.5 * ((y_[:, None, :] - th @ X.T) ** 2 + math.log(2.0 * math.pi)).sum(-1)
    got = nmc_eig(ll, theta, y, theta_inner)
    exact = float(linear_gaussian_eig(X, torch.eye(2, dtype=torch.float64)))
    assert abs(float(got["eig"]) - exact) <= 4 * float(got["se"]) and float(got["se"]) < 0.03


def test_nmc_eig_inner_shapes():
    theta = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    y = torch.tensor([[0.5], [-0.2]], dtype=torch.float64)
    theta_inner = torch.tensor([[-1.0], [0.0], [2.0]], dtype=torch.float64)
    shared = nmc_eig(_scalar_gauss_ll, theta, y, theta_inner)
    per_n = nmc_eig(_scalar_gauss_ll, theta, y, theta_inner.expand(2, 3, 1))
    assert torch.allclose(shared["eig"], per_n["eig"], atol=1e-12, rtol=0)
    assert torch.allclose(shared["se"], per_n["se"], atol=1e-12, rtol=0)


def test_pce_eig_hand_oracle():
    theta = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    y = torch.tensor([[0.5], [-0.2]], dtype=torch.float64)
    theta_c = torch.tensor([[-1.0], [0.0], [2.0]], dtype=torch.float64)
    got = pce_eig(_scalar_gauss_ll, theta, y, theta_c)
    c = -0.5 * math.log(2.0 * math.pi)
    terms = []
    for n in range(2):
        yn, tn = float(y[n, 0]), float(theta[n, 0])
        outer = c - 0.5 * (yn - tn) ** 2
        vals = [outer] + [c - 0.5 * (yn - float(theta_c[m, 0])) ** 2 for m in range(3)]
        m_max = max(vals)
        lse = m_max + math.log(sum(math.exp(v - m_max) for v in vals))
        terms.append(outer - (lse - math.log(4)))
    assert torch.allclose(got["eig"], torch.tensor(sum(terms) / 2, dtype=torch.float64), atol=1e-12, rtol=0)
    assert torch.allclose(got["se"], torch.tensor(statistics.stdev(terms) / math.sqrt(2), dtype=torch.float64), atol=1e-12, rtol=0)


def test_pce_eig_linear_gaussian_oracle():
    X = torch.tensor([[1.0, -1.0], [1.0, 1.0]], dtype=torch.float64)
    g = torch.Generator().manual_seed(0)
    theta = torch.randn(5000, 2, generator=g, dtype=torch.float64)
    y = theta @ X.T + torch.randn(5000, 2, generator=g, dtype=torch.float64)
    theta_c = torch.randn(1000, 2, generator=g, dtype=torch.float64)
    ll = lambda y_, th: -0.5 * ((y_[:, None, :] - th @ X.T) ** 2 + math.log(2.0 * math.pi)).sum(-1)
    got = pce_eig(ll, theta, y, theta_c)
    assert abs(float(got["eig"]) - math.log(3.0)) <= 4 * float(got["se"])
    assert float(got["se"]) < 0.03 and float(got["eig"]) <= math.log(1001.0)


def test_pce_eig_bound():
    theta = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    y = torch.tensor([[0.5], [-0.2]], dtype=torch.float64)
    got = pce_eig(_scalar_gauss_ll, theta, y, torch.tensor([[-1.0]], dtype=torch.float64))
    assert float(got["eig"]) <= math.log(2.0)


def test_mc_eig_examples():
    root = Path(__file__).resolve().parents[1]
    for name in ("examples/nmc_eig.py", "examples/pce_eig.py"):
        runpy.run_path(str(root / name), run_name="__main__")
