"""Tests for §252 restricted-Newton A/I finish (`linear_newton_finish`)."""

import pytest
import torch

from torchoed import approximate_design, linear_newton_finish, linear_optimal_layer


def _quad5() -> torch.Tensor:
    x = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float64)
    return torch.stack((torch.ones_like(x), x, x.square()), dim=1)


def test_oracle_252_d_a_criterion():
    F = _quad5()
    res = linear_newton_finish(F)
    expected = torch.tensor([0.25, 0.0, 0.5, 0.0, 0.25], dtype=torch.float64)
    assert res["finished"] is True
    assert float((res["weights"] - expected).abs().max()) <= 1e-13
    assert res["efficiency_bound"] >= 1.0 - 1e-13


def test_i_criterion_against_high_accuracy_oracle():
    F = _quad5()
    W = torch.diag(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))
    res = linear_newton_finish(F, W)
    oracle = approximate_design(F, "I", B=W, tol=1e-15, max_iter=10**6)
    assert float((res["weights"] - oracle["weights"]).abs().max()) <= 1e-8
    assert res["efficiency_bound"] >= res["first_order_efficiency"]
    assert res["efficiency_bound"] >= 1.0 - 1e-12


def test_never_worse_and_finishes_on_random_instances():
    # Seeds 2520..2529 (m in [10, 60], p in [2, 5], half with random W > 0) finish >= 5/10.
    finished_count = 0
    for idx in range(10):
        gen = torch.Generator().manual_seed(2520 + idx)
        m = int(torch.randint(10, 61, (1,), generator=gen).item())
        p = int(torch.randint(2, 6, (1,), generator=gen).item())
        F = torch.randn(m, p, generator=gen, dtype=torch.float64)
        W = None
        if idx >= 5:
            G = torch.randn(p, p, generator=gen, dtype=torch.float64)
            W = G @ G.mT + 0.5 * torch.eye(p, dtype=torch.float64)
        res = linear_newton_finish(F, W, max_iter=200)
        assert res["efficiency_bound"] >= res["first_order_efficiency"]
        if res["finished"]:
            finished_count += 1
            assert res["efficiency_bound"] >= 1.0 - 1e-10
    assert finished_count >= 5


def test_zero_newton_steps_matches_layer_exactly():
    F = _quad5()
    res = linear_newton_finish(F, newton_steps=0)
    layer = linear_optimal_layer(F)
    assert res["finished"] is False
    assert torch.equal(res["weights"], layer["weights"])


def test_validation():
    F = _quad5()
    with pytest.raises(ValueError, match="newton_steps"):
        linear_newton_finish(F, newton_steps=-1)
    with pytest.raises(ValueError, match="newton_steps"):
        linear_newton_finish(F, newton_steps=True)
