import math
import torch
import torchoed as t


def test_oracle_a_quadratic_1d():
    x = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float64)
    F = torch.stack([torch.ones_like(x), x, x.square()], dim=1)
    res = t.e_optimal_design(F, tol=1e-3)
    assert res["efficiency_bound"] >= 1.0 - 1e-3
    assert res["value"] <= 0.2 + 1e-12
    assert res["upper"] >= 0.2 - 1e-12
    assert res["value"] >= (1.0 - 1e-3) / 5.0


def test_oracle_b_quadratic_2d():
    pts = [(x, y) for x in (-1.0, 0.0, 1.0) for y in (-1.0, 0.0, 1.0)]
    F = torch.tensor([[1.0, x, y, x * x, x * y, y * y] for x, y in pts], dtype=torch.float64)
    res = t.e_optimal_design(F, tol=1e-3)
    assert res["efficiency_bound"] >= 1.0 - 1e-3
    assert res["value"] <= 0.2 + 1e-12
    assert res["upper"] >= 0.2 - 1e-12
    assert res["value"] >= (1.0 - 1e-3) / 5.0


def test_oracle_c_three_angles():
    angles = torch.tensor([0.0, math.pi / 3.0, 2.0 * math.pi / 3.0], dtype=torch.float64)
    F = torch.stack([angles.cos(), angles.sin()], dim=1)
    res = t.e_optimal_design(F, tol=1e-4)
    assert (1.0 - 1e-4) / 2.0 <= res["value"] <= 0.5 + 1e-12
    assert float(torch.linalg.norm(res["E"] - 0.5 * torch.eye(2, dtype=torch.float64))) <= 1e-2


def test_weak_duality_and_ergodic_rate():
    g = torch.Generator().manual_seed(0)
    F = torch.randn(20, 3, generator=g, dtype=torch.float64)
    L_bd = float(F.square().sum(dim=1).square().sum().sqrt())
    for T in (1, 10, 100, 1000):
        res = t.e_optimal_design(F, tol=0.0, max_iter=T)
        assert res["iterations"] == T
        assert res["value"] <= res["upper"] + 1e-12
        assert res["upper"] - res["value"] <= 2.0 * L_bd / T + 1e-12
