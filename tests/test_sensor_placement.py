import math
import pytest
import torch

from torchoed.solvers.sensor import _psi_and_grad, sensor_placement


def test_sensor_placement_exact_oracle():
    G = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]], dtype=torch.float64)
    K = G @ G.T
    w0 = torch.full((4,), 0.5, dtype=torch.float64)
    psi0, g0 = _psi_and_grad(K, w0, 1.0)
    assert abs(psi0 - math.log(27.0 / 4.0)) <= 1e-14
    assert torch.allclose(g0, torch.tensor([5.0 / 9.0, 5.0 / 9.0, 5.0 / 9.0, 1.0], dtype=torch.float64), atol=1e-14)
    assert abs(float(g0.topk(2).values.sum() - (g0 * w0).sum()) - 2.0 / 9.0) <= 1e-14

    res = sensor_placement(K, 2, sigma=1.0, tol=1e-12)
    assert res["reason"] == "certified"
    psi_star = math.log(208.0 / 27.0)
    assert torch.allclose(res["weights"], torch.tensor([1 / 3, 1 / 3, 1 / 3, 1.0], dtype=torch.float64), atol=1e-5)
    assert abs(res["value"] - psi_star) <= 1e-10 * abs(psi_star)
    assert res["value"] + res["gap"] >= psi_star - 1e-14


def _make_instances():
    gen = torch.Generator().manual_seed(198)
    out = []
    for _ in range(5):
        G = torch.randn(12, 30, generator=gen, dtype=torch.float64)
        A = torch.randn(30, 30, generator=gen, dtype=torch.float64)
        Gamma = (A @ A.T) / 30.0 + 0.5 * torch.eye(30, dtype=torch.float64)
        out.append((G, Gamma, G @ Gamma @ G.T))
    return out


def test_large_side_identity_and_autograd():
    gen = torch.Generator().manual_seed(199)
    inv_s2 = 2.0
    for G, Gamma, K in _make_instances():
        U = torch.linalg.cholesky(Gamma).T @ G.T
        w = torch.rand(12, generator=gen, dtype=torch.float64)
        w = (w * (4.0 / w.sum())).clamp(0.0, 1.0)
        psi_small, g_small = _psi_and_grad(K, w, inv_s2)
        w_var = w.clone().requires_grad_(True)
        psi_dense = torch.linalg.slogdet(torch.eye(30, dtype=torch.float64) + inv_s2 * (U * w_var) @ U.T).logabsdet
        (g_dense,) = torch.autograd.grad(psi_dense, w_var)
        assert abs(psi_small - float(psi_dense.detach())) <= 1e-10
        assert torch.allclose(g_small, g_dense, atol=1e-9, rtol=1e-9)


def test_certificate_validity_and_validation():
    gen = torch.Generator().manual_seed(200)
    sigma, inv_s2 = math.sqrt(0.5), 2.0
    for _, _, K in _make_instances():
        res = sensor_placement(K, 4, sigma=sigma, tol=1e-8)
        bound = res["value"] + res["gap"]
        for _ in range(200):
            v1, v2 = torch.zeros(12, dtype=torch.float64), torch.zeros(12, dtype=torch.float64)
            v1[torch.randperm(12, generator=gen)[:4]] = 1.0
            v2[torch.randperm(12, generator=gen)[:4]] = 1.0
            a = float(torch.rand(1, generator=gen))
            assert _psi_and_grad(K, a * v1 + (1.0 - a) * v2, inv_s2)[0] <= bound + 1e-12
    with pytest.raises(ValueError):
        sensor_placement(torch.eye(3, dtype=torch.float64), 0)
    with pytest.raises(ValueError):
        sensor_placement(torch.ones(2, 3, dtype=torch.float64), 1)
