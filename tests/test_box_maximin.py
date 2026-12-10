"""Tests for §195 (b) branch-and-bound box_maximin_design (#1389)."""

import pytest
import torch

from torchoed import approximate_design, box_hessian_bounds
from torchoed.robust import box_maximin_design


def _mm_features(x: torch.Tensor):
    def features(theta: torch.Tensor) -> torch.Tensor:
        a, b = theta[0], theta[1]
        bx = b + x
        return torch.stack((x / bx, -a * x / (bx * bx)), dim=1)
    return features


def test_michaelis_menten_certified_and_oracle():
    x = torch.arange(1, 21, dtype=torch.float64) / 20.0
    features = _mm_features(x)
    h_bounds = lambda lo, hi: box_hessian_bounds("michaelis_menten", x, lo, hi)
    lo = torch.tensor([1.0, 0.5], dtype=torch.float64)
    hi = torch.tensor([1.0, 1.0], dtype=torch.float64)

    res = box_maximin_design(features, h_bounds, lo, hi, eps=0.1, tol=1e-3)
    assert res["reason"] == "certified"
    assert res["lower"] <= res["upper"]
    assert res["upper"] - res["lower"] <= 0.1 + 0.02

    w = res["weights"]
    assert isinstance(w, torch.Tensor)
    # Independent 2001-point b-grid enclosure oracle
    b_grid = torch.linspace(0.5, 1.0, 2001, dtype=torch.float64)
    a_val = torch.tensor(1.0, dtype=torch.float64)
    m_grid = float("inf")
    for b in b_grid:
        F_b = features(torch.stack((a_val, b)))
        M_w = F_b.T @ (w[:, None] * F_b)
        logdet_w = float(torch.linalg.slogdet(M_w).logabsdet)
        phi_b = float(approximate_design(F_b, "D", tol=1e-12)["value"])
        l_val = 0.5 * (logdet_w - phi_b)
        if l_val < m_grid:
            m_grid = l_val
    assert m_grid >= res["lower"] - 1e-9
    assert m_grid <= res["upper"] + 1e-4


def test_box_maximin_validation():
    x = torch.arange(1, 6, dtype=torch.float64) / 5.0
    features = _mm_features(x)
    h_bounds = lambda lo, hi: box_hessian_bounds("michaelis_menten", x, lo, hi)
    lo = torch.tensor([1.0, 0.5], dtype=torch.float64)
    hi = torch.tensor([1.0, 1.0], dtype=torch.float64)
    with pytest.raises(ValueError):
        box_maximin_design(features, h_bounds, lo, hi, eps=0.0)
