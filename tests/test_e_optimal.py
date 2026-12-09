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


def test_adaptive_oracles_a_and_c():
    x = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float64)
    F = torch.stack([torch.ones_like(x), x, x.square()], dim=1)
    res = t.e_optimal_design(F, tol=1e-3, method="adaptive")
    assert res["efficiency_bound"] >= 1.0 - 1e-3
    assert res["value"] <= 0.2 + 1e-12
    assert res["upper"] >= 0.2 - 1e-12
    assert res["value"] >= (1.0 - 1e-3) / 5.0

    angles = torch.tensor([0.0, math.pi / 3.0, 2.0 * math.pi / 3.0], dtype=torch.float64)
    F_c = torch.stack([angles.cos(), angles.sin()], dim=1)
    res_c = t.e_optimal_design(F_c, tol=1e-4, method="adaptive")
    assert (1.0 - 1e-4) / 2.0 <= res_c["value"] <= 0.5 + 1e-12
    assert float(torch.linalg.norm(res_c["E"] - 0.5 * torch.eye(2, dtype=torch.float64))) <= 1e-2


def test_adaptive_rate():
    g = torch.Generator().manual_seed(0)
    F = torch.randn(20, 3, generator=g, dtype=torch.float64)
    L_bd = float(F.square().sum(dim=1).square().sum().sqrt())
    for T in (1, 10, 100, 1000):
        res = t.e_optimal_design(F, tol=0.0, max_iter=T, method="adaptive")
        assert res["iterations"] == T
        assert res["value"] <= res["upper"] + 1e-12
        assert res["upper"] - res["value"] <= 4.0 * L_bd / T + 1e-12


def test_default_extragradient_unchanged_and_invalid_method():
    x = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float64)
    F = torch.stack([torch.ones_like(x), x, x.square()], dim=1)
    default = t.e_optimal_design(F, tol=1e-3)
    explicit = t.e_optimal_design(F, tol=1e-3, method="extragradient")
    assert torch.equal(default["weights"], explicit["weights"])
    assert torch.equal(default["E"], explicit["E"])
    assert default["iterations"] == explicit["iterations"]
    try:
        t.e_optimal_design(F, method="unknown")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for unknown method")


def test_entropic_oracles_abc():
    x = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float64)
    Fa = torch.stack([torch.ones_like(x), x, x.square()], dim=1)
    ra = t.e_optimal_design(Fa, tol=1e-3, method="entropic")
    assert ra["efficiency_bound"] >= 1.0 - 1e-3 and ra["value"] <= 0.2 + 1e-12 and ra["upper"] >= 0.2 - 1e-12 and ra["value"] >= (1.0 - 1e-3) / 5.0
    pts = [(u, v) for u in (-1.0, 0.0, 1.0) for v in (-1.0, 0.0, 1.0)]
    Fb = torch.tensor([[1.0, u, v, u * u, u * v, v * v] for u, v in pts], dtype=torch.float64)
    rb = t.e_optimal_design(Fb, tol=1e-3, method="entropic")
    assert rb["efficiency_bound"] >= 1.0 - 1e-3 and rb["value"] <= 0.2 + 1e-12 and rb["upper"] >= 0.2 - 1e-12 and rb["value"] >= (1.0 - 1e-3) / 5.0
    angles = torch.tensor([0.0, math.pi / 3.0, 2.0 * math.pi / 3.0], dtype=torch.float64)
    Fc = torch.stack([angles.cos(), angles.sin()], dim=1)
    rc = t.e_optimal_design(Fc, tol=1e-4, method="entropic")
    assert (1.0 - 1e-4) / 2.0 <= rc["value"] <= 0.5 + 1e-12 and float(torch.linalg.norm(rc["E"] - 0.5 * torch.eye(2, dtype=torch.float64))) <= 1e-2


def test_entropic_rate():
    F = torch.randn(20, 3, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    R = float(F.square().sum(dim=1).max())
    for T in (1, 10, 100, 1000):
        res = t.e_optimal_design(F, tol=0.0, max_iter=T, method="entropic")
        assert res["iterations"] == T and res["value"] <= res["upper"] + 1e-12
        assert res["upper"] - res["value"] <= 2.0 * R * (math.log(20) + math.log(3)) / T + 1e-12


def test_entropic_scaling():
    x = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float64)
    F = 100.0 * torch.stack([torch.ones_like(x), x, x.square()], dim=1)
    res = t.e_optimal_design(F, tol=1e-3, method="entropic")
    assert res["efficiency_bound"] >= 1.0 - 1e-3 and abs(res["value"] - 2000.0) / 2000.0 <= 1e-3
