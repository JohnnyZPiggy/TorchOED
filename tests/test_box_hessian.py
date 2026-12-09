import itertools
import math
import pytest
import torch
from torch.autograd.functional import jacobian
from torchoed import approximate_design, box_lower_bound
from torchoed.robust import box_hessian_bounds


def _model_f(model: str, x: torch.Tensor, th: torch.Tensor) -> torch.Tensor:
    if model == "michaelis_menten":
        bx = th[1] + x
        return torch.stack([x / bx, -th[0] * x / (bx * bx)], dim=-1)
    if model == "emax":
        bx = th[2] + x
        return torch.stack([torch.ones_like(x), x / bx, -th[1] * x / (bx * bx)], dim=-1)
    if model == "exp_decay":
        eb = torch.exp(-th[1] * x)
        return torch.stack([eb, -th[0] * x * eb], dim=-1)
    s = 0.5 / torch.cosh(0.5 * (th[0] + th[1] * x))
    return torch.stack([s, s * x], dim=-1)


def test_box_hessian_bounds_analytic_185():
    x1, x0, z2 = torch.tensor([1.0], dtype=torch.float64), torch.tensor([0.0], dtype=torch.float64), torch.zeros(2, dtype=torch.float64)
    b1 = torch.tensor([0.0, 1.0], dtype=torch.float64)
    assert math.isclose(box_hessian_bounds("michaelis_menten", x1, b1, b1).item(), math.sqrt(3.0) / 4.0, abs_tol=1e-15)
    assert math.isclose(box_hessian_bounds("exp_decay", x1, z2, z2).item(), math.sqrt(3.0), abs_tol=1e-15)
    assert math.isclose(box_hessian_bounds("logistic", x0, z2, z2).item(), 0.125, abs_tol=1e-15)


@pytest.mark.parametrize("model", ["michaelis_menten", "emax", "exp_decay", "logistic"])
def test_box_hessian_bounds_autograd_oracle(model: str):
    g = torch.Generator().manual_seed(185)
    ang = torch.linspace(0.0, math.pi, 181, dtype=torch.float64)
    U = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)
    for _ in range(3):
        x = 0.05 + 2.95 * torch.rand(5, generator=g, dtype=torch.float64)
        if model == "michaelis_menten":
            lo = torch.tensor([-1.5, 0.3], dtype=torch.float64) + torch.rand(2, generator=g, dtype=torch.float64) * torch.tensor([3.0, 1.0], dtype=torch.float64)
        elif model == "emax":
            lo = torch.tensor([-1.0, -1.5, 0.3], dtype=torch.float64) + torch.rand(3, generator=g, dtype=torch.float64) * torch.tensor([2.0, 3.0, 1.0], dtype=torch.float64)
        else:
            lo = -1.5 + 3.0 * torch.rand(2, generator=g, dtype=torch.float64)
        hi = lo + 0.1 + 0.8 * torch.rand(lo.shape[0], generator=g, dtype=torch.float64)
        H = box_hessian_bounds(model, x, lo, hi)
        grids = [torch.linspace(lo[j].item(), hi[j].item(), 2 if (model == "emax" and j == 0) else 7, dtype=torch.float64) for j in range(lo.shape[0])]
        sup = torch.zeros_like(H)
        for vals in itertools.product(*grids):
            th = torch.stack(vals)
            T = jacobian(lambda t: jacobian(lambda s: _model_f(model, x, s), t, create_graph=True, vectorize=True), th, vectorize=True)
            if model == "emax":
                assert T[:, 0].abs().max().item() == 0.0
                T = T[:, 1:, 1:, 1:]
            with torch.no_grad():
                sup = torch.maximum(sup, ((T @ U.T).transpose(-1, -2) @ U.T).norm(dim=1).amax(dim=(-2, -1)))
        assert (sup <= H * (1.0 + 1e-12)).all()
        assert (sup >= (H * (1.0 - 1e-3) if model == "logistic" else H / math.sqrt(3.0) - 1e-12)).all()


def test_box_hessian_bounds_composes_with_box_lower_bound():
    x = 0.05 * torch.arange(1, 21, dtype=torch.float64)
    lo, hi = torch.tensor([0.99, 0.495], dtype=torch.float64), torch.tensor([1.01, 0.505], dtype=torch.float64)
    th0, hw, w = 0.5 * (lo + hi), 0.5 * (hi - lo), torch.full((20,), 1.0 / 20.0, dtype=torch.float64)
    F0 = _model_f("michaelis_menten", x, th0)
    J0 = jacobian(lambda t: _model_f("michaelis_menten", x, t), th0)
    res = box_lower_bound(F0, J0, box_hessian_bounds("michaelis_menten", x, lo, hi), w, hw)
    l0 = 0.5 * (torch.linalg.slogdet(F0.T @ (w[:, None] * F0)).logabsdet.item() - approximate_design(F0, "D", tol=1e-9)["value"])
    assert math.isfinite(res["lower"]) and res["lower"] <= l0 + 1e-12


def test_box_hessian_bounds_validation():
    x, lo, hi = torch.tensor([0.5, 1.0], dtype=torch.float64), torch.tensor([0.5, 0.5], dtype=torch.float64), torch.tensor([1.0, 1.0], dtype=torch.float64)
    with pytest.raises(ValueError):
        box_hessian_bounds("foo", x, lo, hi)
    with pytest.raises(ValueError):
        box_hessian_bounds("michaelis_menten", x, torch.tensor([0.5, 0.0], dtype=torch.float64), hi)
    with pytest.raises(ValueError):
        box_hessian_bounds("michaelis_menten", torch.tensor([-0.1, 1.0], dtype=torch.float64), lo, hi)
