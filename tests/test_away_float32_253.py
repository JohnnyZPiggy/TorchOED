"""Tests for §246/§253 away-step Frank-Wolfe float32 search + float64 finish."""

import pytest
import torch

from torchoed import approximate_design


def test_default_away_unchanged():
    gen = torch.Generator().manual_seed(1784)
    F = torch.randn(2000, 6, generator=gen, dtype=torch.float64)
    res_default = approximate_design(F, "D", method="away", tol=1e-8)
    res_f64 = approximate_design(F, "D", method="away", tol=1e-8, gram="float64")
    assert torch.equal(res_default["weights"], res_f64["weights"])


def test_away_float32_matches_float64_oracle():
    gen = torch.Generator().manual_seed(1784)
    F = torch.randn(2000, 6, generator=gen, dtype=torch.float64)
    oracle = approximate_design(F, "D", method="away", tol=1e-12)
    res = approximate_design(F, "D", method="away", tol=1e-8, gram="float32")
    assert res["efficiency_bound"] >= 1.0 - 1e-8
    assert abs(float(res["value"]) - float(oracle["value"])) <= 1e-7


def test_quad5_oracle():
    x = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float64)
    F = torch.stack((torch.ones_like(x), x, x.square()), dim=1)
    res = approximate_design(F, "D", method="away", tol=1e-8, gram="float32")
    expected = torch.tensor([1 / 3, 0.0, 1 / 3, 0.0, 1 / 3], dtype=torch.float64)
    assert float((res["weights"] - expected).abs().max()) <= 1e-6


def test_mirror_float32_rejected():
    F = torch.randn(20, 3, generator=torch.Generator().manual_seed(1784), dtype=torch.float64)
    with pytest.raises(ValueError, match="float32"):
        approximate_design(F, "D", method="mirror", gram="float32")
