"""Tests for warm-started maximin active-set interior sub-solves (#2278)."""

import pytest
import torch

import torchoed.solvers.maximin as mm
from torchoed import maximin_design
from torchoed.solvers.interior_point import _interior_maximin


def _exp_decay_instance():
    x = torch.linspace(0.0, 1.0, 20_001, dtype=torch.float64)
    b = torch.linspace(1.0, 5.0, 3, dtype=torch.float64)
    eb = torch.exp(-b[:, None] * x[None, :])
    return torch.stack((eb, -x[None, :] * eb), dim=-1)


@pytest.mark.parametrize("criterion", ["D", "A", "I"])
def test_warm_start_active_set(criterion, monkeypatch):
    F = _exp_decay_instance()
    B = (
        torch.tensor([[1.5, 0.0], [0.0, 1.0]], dtype=torch.float64).expand(3, 2, 2).clone()
        if criterion == "I"
        else None
    )
    warm = maximin_design(F, criterion, B=B, method="interior")
    orig = mm._maximin_interior

    def cold_sub(Fs, crit, Bm, loc, bnd, sub_tol, max_iter, evaluate=None, w0=None, lam0=None):
        return orig(Fs, crit, Bm, loc, bnd, sub_tol, max_iter, evaluate=evaluate, w0=None, lam0=None)

    monkeypatch.setattr(mm, "_maximin_interior", cold_sub)
    cold = maximin_design(F, criterion, B=B, method="interior")
    assert warm["reason"] == "certified" and cold["reason"] == "certified"
    assert abs(float(warm["worst_efficiency_lower"]) - float(cold["worst_efficiency_lower"])) <= 1e-6  # both certified at tol; agreement is only guaranteed to tol
    if criterion != "I":  # I warm start can cost iterations (S1-M1 45 -> 68, #2278); measured in #2287
        assert int(warm["iterations"]) <= int(cold["iterations"])


def test_interior_none_bit_identical():
    g = torch.Generator().manual_seed(2278)
    F = torch.randn((3, 50, 2), dtype=torch.float64, generator=g)
    local, bounds = mm._maximin_locals(F, "D", None, 1e-9, 100_000)
    r1 = mm._maximin_interior(F, "D", None, local, bounds, 1e-6, 200)
    r2 = mm._maximin_interior(F, "D", None, local, bounds, 1e-6, 200, w0=None, lam0=None)
    assert torch.equal(r1["weights"], r2["weights"])
    assert torch.equal(r1["lam"], r2["lam"])
    assert int(r1["iterations"]) == int(r2["iterations"])
    assert r1["reason"] == r2["reason"]
