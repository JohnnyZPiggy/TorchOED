"""Tests for §189 safe D screening inside multiplicative approximate_design (#1338)."""

import pytest
import torch

from torchoed import approximate_design


def test_quadratic_oracle_screened():
    x = torch.linspace(-1.0, 1.0, 21, dtype=torch.float64)
    F = torch.stack((torch.ones_like(x), x, x.square()), dim=1)
    res = approximate_design(F, "D", method="multiplicative", screen_every=10, tol=1e-9)
    w = res["weights"]
    support = (w > 1e-6).nonzero().flatten().tolist()
    assert support == [0, 10, 20]
    assert torch.allclose(w[support], torch.full((3,), 1.0 / 3.0, dtype=torch.float64), atol=1e-6)
    assert res["efficiency_bound"] >= 1.0 - 1e-9
    assert bool((w == 0.0).any())


@pytest.mark.parametrize(("seed", "p"), [(11, 3), (22, 5), (33, 8)])
def test_screened_matches_unscreened_optimum(seed, p):
    g = torch.Generator().manual_seed(seed)
    F = torch.randn(2000, p, dtype=torch.float64, generator=g)
    ref = approximate_design(F, "D", tol=1e-10)
    scr = approximate_design(F, "D", method="multiplicative", screen_every=10, tol=1e-10)
    assert abs(float(scr["value"]) - float(ref["value"])) <= 1e-8
    removed = scr["weights"] == 0.0
    assert bool(removed.any())
    assert bool((ref["weights"][removed] <= 1e-9).all())


def test_screen_every_zero_and_validation():
    g = torch.Generator().manual_seed(7)
    F = torch.randn(40, 4, dtype=torch.float64, generator=g)
    w0 = approximate_design(F, "D", method="multiplicative", tol=1e-6)["weights"]
    w1 = approximate_design(F, "D", method="multiplicative", tol=1e-6, screen_every=0)["weights"]
    assert torch.equal(w0, w1)
    with pytest.raises(ValueError):
        approximate_design(F, "I", B=torch.eye(F.shape[1], dtype=F.dtype), method="multiplicative", screen_every=5)
    with pytest.raises(ValueError):
        approximate_design(F, "D", method="pairwise", screen_every=5)


def test_away_quadratic_oracle_screened():
    x = torch.linspace(-1.0, 1.0, 21, dtype=torch.float64)
    F = torch.stack((torch.ones_like(x), x, x.square()), dim=1)
    res = approximate_design(F, "D", method="away", screen_every=10, tol=1e-9)
    w = res["weights"]
    support = (w > 1e-6).nonzero().flatten().tolist()
    assert support == [0, 10, 20]
    assert torch.allclose(w[support], torch.full((3,), 1.0 / 3.0, dtype=torch.float64), atol=1e-6)
    assert res["efficiency_bound"] >= 1.0 - 1e-9
    assert bool((w == 0.0).any())


@pytest.mark.parametrize(("seed", "p"), [(11, 3), (22, 5), (33, 8)])
def test_away_screened_matches_unscreened_optimum(seed, p):
    g = torch.Generator().manual_seed(seed)
    F = torch.randn(2000, p, dtype=torch.float64, generator=g)
    ref = approximate_design(F, "D", method="away", tol=1e-10)
    scr = approximate_design(F, "D", method="away", screen_every=10, tol=1e-10)
    assert abs(float(scr["value"]) - float(ref["value"])) <= 1e-8
    removed = scr["weights"] == 0.0
    assert bool(removed.any())
    assert bool((ref["weights"][removed] <= 1e-9).all())
