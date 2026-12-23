import sys
from pathlib import Path

import pytest
import torch

from torchoed.causal import _pooled_graph_kl, _pooled_rate_se, graph_kl_rates, graph_rate_allocation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "p16"))
from cases import cases  # noqa: E402


def test_identity_of_forms_312():
    parents = torch.tensor(
        [[False, False, False], [True, False, False], [False, True, False]],
        dtype=torch.bool,
    )
    weights = torch.tensor(
        [[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.0, -0.9, 0.0]],
        dtype=torch.float64,
    )
    alts = torch.stack([
        torch.tensor([[False, False, False], [False, False, False], [False, True, False]], dtype=torch.bool),
        torch.tensor([[False, False, False], [True, False, False], [False, False, False]], dtype=torch.bool),
        torch.tensor([[False, False, False], [False, False, False], [True, False, False]], dtype=torch.bool),
    ])
    sigma = torch.tensor([1.0, 0.8, 1.1], dtype=torch.float64)
    targets = [(), (0,), (1,), (2,)]
    gen = torch.Generator().manual_seed(0)
    out = graph_kl_rates(weights, parents, alts, sigma, targets, phi="tanh", draws=4000, generator=gen)
    samples = out["samples"]
    assert isinstance(samples, list) and len(samples) == len(targets)
    for xi in (
        torch.full((len(targets),), 1.0 / len(targets), dtype=torch.float64),
        torch.tensor([0.1, 0.4, 0.2, 0.3], dtype=torch.float64),
    ):
        s_schur, _ = _pooled_graph_kl(out["moments"], targets, sigma, xi)
        s_res, se = _pooled_rate_se(samples, alts, targets, sigma, xi, "tanh")
        assert torch.allclose(s_res, s_schur, rtol=1e-10, atol=1e-12)
        assert bool((se >= 0.0).all()) and bool(torch.isfinite(se).all())


def test_exact_se_arithmetic_312():
    alts = torch.zeros((1, 1, 1), dtype=torch.bool)
    sigma = torch.tensor([1.0], dtype=torch.float64)
    xi = torch.tensor([1.0], dtype=torch.float64)
    s1, se1 = _pooled_rate_se([torch.tensor([[1.0], [2.0]], dtype=torch.float64)], alts, [()], sigma, xi, "tanh")
    assert abs(float(s1[0]) - 0.75) <= 1e-15
    assert abs(float(se1[0].square()) - 9.0 / 16.0) <= 1e-15
    s2, _ = _pooled_rate_se([torch.tensor([[0.5], [0.5]], dtype=torch.float64)], alts, [()], sigma, xi, "tanh")
    assert abs(float(s2[0]) - (-0.375)) <= 1e-15
    assert float(s2[0].clamp_min(0.0)) == 0.0


def test_c5_unresolved_regression_312():
    case = next(c for c in cases() if c["id"] == "P16-C5")
    parents = case["adj"].to(torch.bool)
    weights = case["B"]
    alts = torch.stack([cand["adj"].to(torch.bool) for cand in case["candidates"][1:]])
    sigma = case["sigma"]
    targets = [()] + [(j,) for j in range(case["q"])]
    gen = torch.Generator().manual_seed(0)
    res = graph_rate_allocation(
        weights, parents, alts, sigma, targets,
        phi="tanh", draws=20_000, generator=gen,
    )
    assert res["value"] > 0.0
    unres = res["unresolved"]
    assert bool(unres.any())
    assert bool((res["rates"][~unres] > 0.0).all())
    assert bool(torch.isnan(res["se"][unres]).all())
    assert bool(torch.isfinite(res["se"][~unres]).all())
