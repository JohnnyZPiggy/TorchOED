"""Tests for box_affine_bound (P9 gate §197)."""
import math
import pytest
import torch

from torchoed.approximate import approximate_design
from torchoed.robust import box_affine_bound, box_hessian_bounds


def _mm_features_and_jac(x: torch.Tensor, a: float, b: float) -> tuple[torch.Tensor, torch.Tensor]:
    bx = b + x
    F = torch.stack([x / bx, -a * x / (bx * bx)], dim=1)
    J = torch.zeros(x.shape[0], 2, 2, dtype=torch.float64)
    J[:, 0, 1] = J[:, 1, 0] = -x / (bx * bx)
    J[:, 1, 1] = 2.0 * a * x / (bx ** 3)
    return F, J


def _mm_grid_min(x: torch.Tensor, w: torch.Tensor, c: torch.Tensor, r: torch.Tensor) -> float:
    s = torch.linspace(-1.0, 1.0, 11, dtype=torch.float64)
    best = float("inf")
    for sa in s:
        for sb in s:
            F, _ = _mm_features_and_jac(x, float(c[0] + sa * r[0]), float(c[1] + sb * r[1]))
            v = approximate_design(F, "D", tol=1e-12)["weights"]
            val = 0.5 * (torch.linalg.slogdet(F.T @ (w[:, None] * F)).logabsdet.item()
                         - torch.linalg.slogdet(F.T @ (v[:, None] * F)).logabsdet.item())
            best = min(best, val)
    return best


def test_exact_closed_form_197a():
    F0 = torch.tensor([[1.0], [1.0]], dtype=torch.float64)
    J0 = torch.tensor([[[1.0]], [[-1.0]]], dtype=torch.float64)
    H = torch.zeros(2, dtype=torch.float64)
    w = torch.tensor([0.5, 0.5], dtype=torch.float64)
    r = torch.tensor([0.1], dtype=torch.float64)
    res = box_affine_bound(F0, J0, H, w, r, M0=torch.ones(1, 1, dtype=torch.float64))
    expected = -0.2 - 0.01 * (1.0 + 0.5 * (2.0 / 0.79 + (2.2 ** 2) / (0.79 ** 2)))
    assert math.isclose(res["lower"], expected, rel_tol=1e-12)
    thetas = torch.linspace(-0.1, 0.1, 201, dtype=torch.float64)
    true_min = float((torch.log1p(thetas * thetas) - 2.0 * torch.log1p(thetas.abs())).min())
    assert res["lower"] <= true_min
    with pytest.raises(ValueError):
        box_affine_bound(F0, J0, H, w, r, M0=torch.zeros(1, 1, dtype=torch.float64))


def test_mm_validity_and_approximate_m0():
    x = torch.arange(1, 21, dtype=torch.float64) / 20.0
    g = torch.Generator().manual_seed(197)
    pos_mu = 0
    for idx in range(12):
        c = torch.tensor([0.5 + 1.5 * float(torch.rand(1, generator=g)),
                          0.2 + 0.8 * float(torch.rand(1, generator=g))], dtype=torch.float64)
        r = c * (0.001 * torch.rand(2, dtype=torch.float64, generator=g))
        w = -torch.rand(20, dtype=torch.float64, generator=g).clamp_min(1e-12).log()
        w /= w.sum()
        F0, J0 = _mm_features_and_jac(x, float(c[0]), float(c[1]))
        H = box_hessian_bounds("michaelis_menten", x, c - r, c + r)
        res = box_affine_bound(F0, J0, H, w, r)
        grid_min = _mm_grid_min(x, w, c, r)
        if res["mu"] > 0.0:
            pos_mu += 1
            assert res["lower"] <= grid_min + 1e-10
        if idx < 3:
            res_u = box_affine_bound(F0, J0, H, w, r, M0=F0.T @ (F0 / 20.0))
            if res_u["mu"] > 0.0:
                assert res_u["lower"] <= grid_min + 1e-10
    assert pos_mu >= 8
