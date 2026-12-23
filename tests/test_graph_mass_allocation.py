import math

import torch

from torchoed.causal import graph_mass_allocation


def _quadrature_case():
    graphs = torch.tensor(
        [[[False, False], [True, False]], [[False, True], [False, False]]],
        dtype=torch.bool,
    )
    prior = torch.tensor([0.6, 0.4], dtype=torch.float64)
    weight_means = torch.zeros((2, 2, 2), dtype=torch.float64)
    weight_means[0, 1, 0] = 0.7
    weight_means[1, 0, 1] = -0.5
    weight_covs = [
        torch.tensor([[0.16]], dtype=torch.float64),
        torch.tensor([[0.1225]], dtype=torch.float64),
    ]
    sigma = torch.tensor([0.8, 0.6], dtype=torch.float64)
    return graphs, prior, weight_means, weight_covs, sigma


def test_graph_mass_allocation_quadrature_oracle() -> None:
    graphs, prior, wm, wc, sigma = _quadrature_case()
    grid = torch.linspace(-8.0, 8.0, 801, dtype=torch.float64)
    x0, x1 = torch.meshgrid(grid, grid, indexing="ij")
    s0, s1 = sigma[0], sigma[1]
    def _log_gauss(x, var):
        return -0.5 * (math.log(2.0 * math.pi) + torch.log(var) + x.square() / var)
    v0 = 0.16 * x0.square() + s1.square()
    v1 = 0.1225 * x1.square() + s0.square()
    w0 = prior[0] * torch.exp(_log_gauss(x0, s0.square()) + _log_gauss(x1 - 0.7 * x0, v0))
    w1 = prior[1] * torch.exp(_log_gauss(x1, s1.square()) + _log_gauss(x0 + 0.5 * x1, v1))
    integ = (w0.square() + w1.square()) / (w0 + w1).clamp_min(1e-300)
    u_quad = float(torch.trapezoid(torch.trapezoid(integ, grid, dim=1), grid, dim=0).item())
    res = graph_mass_allocation(
        graphs, prior, wm, wc, sigma, [()], 1,
        draws=200_000, generator=torch.Generator().manual_seed(12345),
    )
    assert abs(res["value"] - u_quad) <= 4.0 * res["se"]


def test_graph_mass_allocation_determinism_and_feasibility() -> None:
    graphs, prior, wm, wc, sigma = _quadrature_case()
    menu = [(), (0,), (1,)]
    r1 = graph_mass_allocation(
        graphs, prior, wm, wc, sigma, menu, 7,
        draws=200, step=2, generator=torch.Generator().manual_seed(99),
    )
    r2 = graph_mass_allocation(
        graphs, prior, wm, wc, sigma, menu, 7,
        draws=200, step=2, generator=torch.Generator().manual_seed(99),
    )
    assert torch.equal(r1["counts"], r2["counts"])
    assert r1["value"] == r2["value"] and r1["se"] == r2["se"]
    assert int(r1["counts"].sum().item()) == 7 and bool((r1["counts"] >= 0).all())
    c0 = torch.tensor([2, 3, 2], dtype=torch.long)
    r3 = graph_mass_allocation(
        graphs, prior, wm, wc, sigma, menu, 7,
        starts=[c0], draws=100, step=10, generator=torch.Generator().manual_seed(7),
    )
    assert r3["evaluated"] == 1
    assert torch.equal(r3["counts"], c0)
