"""Tests for P5_GATE §174 multiplicative approximate_design method."""
import math

import pytest
import torch

from torchoed import approximate_design, d_optimality, weighted_information


def test_section_174_exact_oracle():
    x = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)
    F = torch.stack((torch.ones_like(x), x, x * x), dim=1)
    w0 = torch.tensor([0.5, 0.25, 0.25], dtype=torch.float64)

    res_d = approximate_design(F, "D", initial_weights=w0, max_iter=1, method="multiplicative")
    assert torch.allclose(res_d["weights"], torch.full((3,), 1 / 3, dtype=torch.float64), atol=1e-15, rtol=0)
    assert abs(float(res_d["value"]) - math.log(4 / 27)) <= 1e-12

    res_a = approximate_design(F, "A", initial_weights=w0, max_iter=1, method="multiplicative")
    assert torch.allclose(res_a["weights"], torch.tensor([0.25, 0.5, 0.25], dtype=torch.float64), atol=1e-15, rtol=0)
    assert abs(float(res_a["value"]) - (-8.0)) <= 1e-12


@pytest.mark.parametrize("criterion", ["D", "A", "I"])
def test_multiplicative_monotonicity(criterion):
    for seed in range(10):
        gen = torch.Generator().manual_seed(seed)
        F = torch.randn((30, 3), generator=gen, dtype=torch.float64)
        B = None
        if criterion == "I":
            g = torch.randn((3,), generator=gen, dtype=torch.float64)
            B = torch.outer(g, g)
        vals = [
            float(approximate_design(F, criterion, B=B, tol=0.0, max_iter=k, method="multiplicative")["value"])
            for k in range(41)
        ]
        for prev, curr in zip(vals, vals[1:]):
            assert curr >= prev - 1e-12 * max(1.0, abs(prev))


@pytest.mark.parametrize("criterion", ["D", "A"])
def test_multiplicative_convergence_vs_pairwise(criterion):
    x = torch.linspace(-1.0, 1.0, 201, dtype=torch.float64)
    F = torch.stack((torch.ones_like(x), x, x * x), dim=1)
    res_m = approximate_design(F, criterion, tol=1e-6, max_iter=100_000, method="multiplicative")
    res_p = approximate_design(F, criterion, tol=1e-9, max_iter=100_000, method="pairwise")
    assert res_m["efficiency_bound"] >= 1.0 - 1e-6
    assert abs(float(res_m["value"]) - float(res_p["value"])) <= 1e-5 * abs(float(res_p["value"]))
    if criterion == "D":
        x_opt = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)
        F_opt = torch.stack((torch.ones_like(x_opt), x_opt, x_opt * x_opt), dim=1)
        d_opt = float(d_optimality(weighted_information(F_opt, torch.full((3,), 1 / 3, dtype=torch.float64))))
        assert abs(float(res_m["value"]) - d_opt) <= 1e-5 * abs(d_opt)


def test_multiplicative_rejects_3d():
    F3 = torch.randn((2, 6, 3), dtype=torch.float64)
    with pytest.raises(ValueError, match="away/multiplicative"):
        approximate_design(F3, "D", method="multiplicative")
