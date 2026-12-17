import math

import pytest
import torch

from torchoed.causal import graph_posterior_rate_allocation

TARGETS = [(), (0,), (1,)]
SIGMA = torch.tensor([1.0, 1.0], dtype=torch.float64)


def _pair_graphs() -> torch.Tensor:
    g = torch.zeros((2, 2, 2), dtype=torch.bool)
    g[0, 1, 0] = True  # G0: 0 -> 1
    g[1, 0, 1] = True  # G1: 1 -> 0
    return g


def test_symmetric_point_mass_oracle():
    graphs = _pair_graphs()
    prior = torch.tensor([0.5, 0.5], dtype=torch.float64)
    means = graphs.to(torch.float64)
    covs = [torch.zeros((1, 1), dtype=torch.float64), torch.zeros((1, 1), dtype=torch.float64)]
    out = graph_posterior_rate_allocation(
        graphs, prior, means, covs, SIGMA, TARGETS, weight_draws=2,
    )
    assert out["value"] <= 5.0 / 18.0 + 1e-12
    assert out["value"] >= 5.0 / 18.0 - 1e-4
    assert torch.allclose(out["weights"], torch.full((3,), 1.0 / 3.0, dtype=torch.float64), atol=2e-2)
    assert out["se"] == 0.0


def test_supergraph_exclusion():
    graphs = torch.zeros((2, 2, 2), dtype=torch.bool)
    graphs[1, 1, 0] = True  # empty, G0
    prior = torch.tensor([0.5, 0.5], dtype=torch.float64)
    means = graphs.to(torch.float64)
    covs = [torch.zeros((0, 0), dtype=torch.float64), torch.zeros((1, 1), dtype=torch.float64)]
    out = graph_posterior_rate_allocation(
        graphs, prior, means, covs, SIGMA, TARGETS, weight_draws=2,
    )
    assert abs(out["value"] - 0.25) <= 1e-4
    assert out["value"] <= 0.25 + 1e-12


def test_weight_uncertainty_quadrature_oracle():
    np = pytest.importorskip("numpy")
    graphs = _pair_graphs()
    prior = torch.tensor([0.5, 0.5], dtype=torch.float64)
    means = graphs.to(torch.float64)
    covs = [torch.tensor([[0.25]], dtype=torch.float64), torch.tensor([[0.25]], dtype=torch.float64)]
    gen = torch.Generator().manual_seed(0)
    out = graph_posterior_rate_allocation(
        graphs, prior, means, covs, SIGMA, TARGETS,
        weight_draws=2000, generator=gen, max_iter=200,
    )
    o, u, v = [float(x) for x in out["weights"].tolist()]
    nodes, weights = np.polynomial.hermite_e.hermegauss(80)
    weights = weights / math.sqrt(2.0 * math.pi)
    w = 1.0 + 0.5 * nodes
    w2 = w * w
    k0 = 0.5 * ((o + u) * w2 - (o * o * w2) / (o * (1.0 + w2) + v))
    k1 = 0.5 * ((o + v) * w2 - (o * o * w2) / (o * (1.0 + w2) + u))
    f_gh = 0.5 * float(np.sum(weights * k0)) + 0.5 * float(np.sum(weights * k1))
    assert out["se"] > 0.0
    assert abs(out["value"] - f_gh) <= 4.0 * out["se"]


def test_tanh_smoke():
    graphs = _pair_graphs()
    prior = torch.tensor([0.5, 0.5], dtype=torch.float64)
    means = graphs.to(torch.float64)
    covs = [torch.zeros((1, 1), dtype=torch.float64), torch.zeros((1, 1), dtype=torch.float64)]
    gen = torch.Generator().manual_seed(0)
    out = graph_posterior_rate_allocation(
        graphs, prior, means, covs, SIGMA, TARGETS,
        phi="tanh", draws=20_000, weight_draws=4, generator=gen, max_iter=50,
    )
    assert math.isfinite(out["value"]) and out["value"] > 0.0
    assert math.isfinite(out["se"])
    assert bool((out["weights"] >= 0).all())
    assert abs(float(out["weights"].sum().item()) - 1.0) <= 1e-12


def test_validation_errors():
    graphs = _pair_graphs()
    prior = torch.tensor([0.5, 0.5], dtype=torch.float64)
    means = graphs.to(torch.float64)
    covs = [torch.zeros((1, 1), dtype=torch.float64), torch.zeros((1, 1), dtype=torch.float64)]
    with pytest.raises(ValueError):
        graph_posterior_rate_allocation(graphs, prior, means, covs, SIGMA, TARGETS, weight_draws=1)

    g_super = torch.zeros((2, 2, 2), dtype=torch.bool)
    g_super[1, 1, 0] = True
    with pytest.raises(ValueError):
        graph_posterior_rate_allocation(
            g_super,
            torch.tensor([1.0, 0.0], dtype=torch.float64),
            g_super.to(torch.float64),
            [torch.zeros((0, 0), dtype=torch.float64), torch.zeros((1, 1), dtype=torch.float64)],
            SIGMA,
            TARGETS,
            weight_draws=2,
        )
