"""§188 and §191 oracle and monotonicity tests for kiefer_design."""
import math
import pytest
import torch

from torchoed import approximate_design, weighted_information
from torchoed.solvers.kiefer import kiefer_design


def _quad5() -> torch.Tensor:
    x = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float64)
    return torch.stack([torch.ones_like(x), x, x * x], dim=1)


def test_exact_first_iterate_191d():
    F = _quad5()
    res = kiefer_design(F, -2.0, rho=0.5, max_iter=1, tol=0.0)
    raw = torch.tensor([21297.0, 11934.0, 34513.0, 11934.0, 21297.0], dtype=torch.float64).sqrt()
    expected = raw / raw.sum()
    torch.testing.assert_close(res["weights"], expected, rtol=0.0, atol=1e-14)
    M1 = weighted_information(F, res["weights"])
    Minv = torch.linalg.inv(M1)
    S1 = float(torch.trace(Minv @ Minv))
    assert S1 < 2885.0 / 49.0


def test_a_oracle_188g():
    res = kiefer_design(_quad5(), -1.0, tol=1e-10)
    assert res["reason"] == "certified"
    expected = torch.tensor([0.25, 0.0, 0.5, 0.0, 0.25], dtype=torch.float64)
    torch.testing.assert_close(res["weights"], expected, rtol=0.0, atol=1e-4)
    assert math.isclose(res["value"], 3.0 / 8.0, rel_tol=1e-9)


def test_independent_a_optimum():
    F = torch.randn(30, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    ref_w = approximate_design(F, "A", tol=1e-12)["weights"]
    ref_val = 3.0 / float(torch.trace(torch.linalg.inv(weighted_information(F, ref_w))))
    res = kiefer_design(F, -1.0, tol=1e-10)
    assert math.isclose(res["value"], ref_val, rel_tol=1e-8)


@pytest.mark.parametrize("q", [-0.5, -2.0, -4.0])
def test_monotonicity_and_certificate(q):
    for seed in range(3):
        F = torch.randn(40, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))
        prev_S = float("inf")
        for t in range(51):
            res = kiefer_design(F, q, max_iter=t, tol=0.0)
            S = 4.0 * (res["value"] ** q)
            assert S <= prev_S * (1.0 + 1e-12)
            assert res["efficiency_bound"] <= 1.0 + 1e-12
            prev_S = S


def test_validation():
    F = _quad5()
    for q, rho in ((0.0, None), (0.5, None), (-2.0, 0.6), (-1.0, 1.0)):
        with pytest.raises(ValueError):
            kiefer_design(F, q, rho=rho)
