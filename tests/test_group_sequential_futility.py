"""Tests for group_sequential_futility (§223, docs/P10_GATE.md)."""

import math

import pytest
import torch

from torchoed.group_sequential import group_sequential_bounds, group_sequential_futility


def test_futility_oracle_223d() -> None:
    t = torch.tensor([1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=torch.float64)
    nb = group_sequential_futility(t, 0.025, 0.1, efficacy="OF", futility="HSD", futility_gamma=-2.0, binding=False)
    assert abs(float(nb["inflation"]) - 1.066513480614) <= 1e-8
    assert torch.allclose(nb["efficacy"], torch.tensor([3.710302873262, 2.511427481269, 1.993047477826], dtype=torch.float64), atol=1e-8, rtol=0.0)
    assert torch.allclose(nb["futility"], torch.tensor([-0.241774840874, 0.936665287802, 1.993047477826], dtype=torch.float64), atol=1e-8, rtol=0.0)

    bd = group_sequential_futility(t, 0.025, 0.1, efficacy="OF", futility="HSD", futility_gamma=-2.0, binding=True)
    assert abs(float(bd["inflation"]) - 1.045387999340) <= 1e-8
    assert torch.allclose(bd["efficacy"], torch.tensor([3.710302873262, 2.511094633240, 1.958069609196], dtype=torch.float64), atol=1e-8, rtol=0.0)
    assert torch.allclose(bd["futility"], torch.tensor([-0.261012299588, 0.909459249041, 1.958069609196], dtype=torch.float64), atol=1e-8, rtol=0.0)


def test_non_binding_efficacy_matches_bounds() -> None:
    for k in (2, 4):
        t = torch.linspace(1.0 / k, 1.0, k, dtype=torch.float64)
        for sp in ("OF", "P"):
            ref = group_sequential_bounds(t, 0.025, spending=sp)["bounds"]
            res = group_sequential_futility(t, 0.025, 0.1, efficacy=sp, binding=False)
            assert torch.allclose(res["efficacy"], ref, atol=1e-12, rtol=0.0)


def test_futility_monte_carlo() -> None:
    t = torch.tensor([1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=torch.float64)
    res = group_sequential_futility(t, 0.025, 0.1, efficacy="OF", futility="HSD", futility_gamma=-2.0, binding=False)
    c, f, mu, b_inc = res["efficacy"], res["futility"], float(res["drift"]), res["beta_increments"]
    n_paths = 400_000
    g = torch.Generator().manual_seed(22301)
    dt = torch.tensor([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=torch.float64)
    inc = torch.randn((n_paths, 3), dtype=torch.float64, generator=g) * torch.sqrt(dt)
    z0 = torch.cumsum(inc, dim=1) / torch.sqrt(t)
    rej0 = float((z0 >= c).any(dim=1).to(torch.float64).mean().item())
    assert abs(rej0 - 0.025) <= 3.0 * math.sqrt(0.025 * 0.975 / n_paths)

    z1 = z0 + mu * torch.sqrt(t)
    alive = torch.ones((n_paths,), dtype=torch.bool)
    rej1 = torch.zeros((n_paths,), dtype=torch.bool)
    for k in range(3):
        hit_e = alive & (z1[:, k] >= c[k])
        hit_f = alive & (~hit_e) & (z1[:, k] < f[k])
        rej1 |= hit_e
        fut_rate = float(hit_f.to(torch.float64).mean().item())
        p_b = float(b_inc[k].item())
        assert abs(fut_rate - p_b) <= 3.0 * math.sqrt(p_b * (1.0 - p_b) / n_paths)
        alive = alive & (~hit_e) & (~hit_f)
    assert abs(float(rej1.to(torch.float64).mean().item()) - 0.9) <= 3.0 * math.sqrt(0.9 * 0.1 / n_paths)


def test_futility_errors() -> None:
    with pytest.raises(ValueError):
        group_sequential_futility(torch.tensor([1.0], dtype=torch.float64))
    with pytest.raises(ValueError):
        group_sequential_futility(torch.tensor([0.5, 1.0], dtype=torch.float64), alpha=0.6)
