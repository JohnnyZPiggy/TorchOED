"""Tests for support-restricted interior-point polish of D/A local optima (#2028)."""
import pytest
import torch

from torchoed import approximate_design, maximin_design
from torchoed.criteria import a_optimality, d_optimality
from torchoed.information import weighted_information
from torchoed.solvers.maximin import _maximin_locals


def _make_F(K: int, m: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    a, b = torch.randn(K, generator=g, dtype=torch.float64), 0.5 + torch.rand(K, generator=g, dtype=torch.float64)
    x = torch.linspace(-3, 3, m, dtype=torch.float64)
    s = torch.sigmoid(a[:, None] + b[:, None] * x)
    return (s * (1 - s)).sqrt()[:, :, None] * torch.stack((torch.ones_like(x), x), -1)


@pytest.mark.parametrize("crit", ["D", "A"])
def test_polish_certifies_short_local_solves(crit: str) -> None:
    F = _make_F(2, 100, 1)
    plain = approximate_design(F[1], crit, tol=1e-9, max_iter=5000)
    assert 1.0 - plain["efficiency_bound"] > 1e-7
    Q_plain = weighted_information(F[1], plain["weights"])
    plain_local = d_optimality(Q_plain) if crit == "D" else -a_optimality(Q_plain)

    local, bounds = _maximin_locals(F, crit, None, 1e-9, 5000)
    for j in (0, 1):
        assert 1.0 - float(bounds[j]) <= 1e-7
    if crit == "D":
        assert float(local[1]) >= float(plain_local) - 1e-12
    else:
        assert float(local[1]) <= float(plain_local) + 1e-12


def test_no_polish_when_already_certified() -> None:
    F = _make_F(2, 100, 1)
    plain = approximate_design(F[0], "D", tol=1e-9, max_iter=5000)
    assert plain["efficiency_bound"] >= 1.0 - 1e-9
    plain_local = d_optimality(weighted_information(F[0], plain["weights"]))

    local, bounds = _maximin_locals(F, "D", None, 1e-9, 5000)
    assert float(local[0]) == float(plain_local)
    assert float(bounds[0]) == float(plain["efficiency_bound"])


def test_maximin_interior_end_to_end_certified() -> None:
    F = _make_F(2, 100, 1)
    result = maximin_design(F, "D", method="interior")
    assert result["reason"] == "certified"
    assert float(result["ratio_bound"]) >= 1.0 - 1e-6
