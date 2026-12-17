"""Tests for maximin_design and maximin_certificate at m = 1_000_001 (#2037)."""
import pytest
import torch

from torchoed import maximin_certificate, maximin_design


def _exp_decay(bs: list[float], m: int = 1_000_001) -> torch.Tensor:
    x = torch.arange(m, dtype=torch.float64) / (m - 1)
    rows = [torch.stack([torch.exp(-b * x), -x * torch.exp(-b * x)], dim=-1) for b in bs]
    return torch.stack(rows, dim=0)


def test_maximin_million_closed_form_oracle():
    F = _exp_decay([1.0])
    r = maximin_design(F, "D", method="interior", tol=1e-6)
    assert r["reason"] == "certified"
    assert abs(float(r["weights"][0]) - 0.5) < 1e-3
    assert abs(float(r["weights"][-1]) - 0.5) < 1e-3


@pytest.mark.parametrize("criterion", ["D", "A"])
def test_maximin_million_two_scenarios_certificate(criterion):
    F = _exp_decay([1.0, 3.0])
    r = maximin_design(F, criterion, method="interior", tol=1e-6)
    assert r["reason"] == "certified"
    assert float(r["ratio_bound"]) >= 1.0 - 1e-6
    cert = maximin_certificate(F, r["weights"], criterion, lam=r["lam"])
    assert abs(float(cert["ratio_bound"]) - float(r["ratio_bound"])) <= 1e-9
