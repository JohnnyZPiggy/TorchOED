"""Tests for gradient_design projected Adam ascent."""
import math
import pytest
import torch

from torchoed import gradient_design, linear_gaussian_eig


def test_gradient_design_bayesian_d_oracle():
    eye = torch.eye(2, dtype=torch.float64)
    objective = lambda X: linear_gaussian_eig(X, eye)
    X0 = torch.tensor([[0.3, 0.1], [-0.2, 0.4]], dtype=torch.float64)
    res = gradient_design(objective, X0)
    target = math.log(3.0)
    assert target - 1e-9 <= res["value"] <= target + 1e-12
    assert float(res["design"].abs().max()) <= 1.0
    assert abs(float(res["history"][0]) - float(objective(X0))) <= 1e-15
    assert abs(abs(float(torch.linalg.det(res["design"]))) - 2.0) <= 1e-9


def test_gradient_design_box_projection():
    objective = lambda X: -(X - 3.0).square().sum()
    X0 = torch.zeros(2, 3, dtype=torch.float64)
    res = gradient_design(objective, X0, lower=0.0, upper=2.0, steps=200, lr=0.1)
    assert torch.equal(res["design"], torch.full((2, 3), 2.0, dtype=torch.float64))
    assert res["value"] == -6.0


def test_gradient_design_validation():
    obj = lambda X: -(X.square().sum())
    X0 = torch.zeros(2, 2, dtype=torch.float64)
    with pytest.raises(ValueError):
        gradient_design(obj, X0, lower=1.0, upper=1.0)
    with pytest.raises(ValueError):
        gradient_design(obj, X0, steps=0)
    with pytest.raises(ValueError):
        gradient_design(obj, torch.zeros(2, 2, dtype=torch.int64))
