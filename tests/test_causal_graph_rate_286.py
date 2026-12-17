"""Tests for graph_kl_rates and graph_rate_allocation (P16 gate §286, #2011)."""
import pytest
import torch
from torchoed.causal import _pooled_graph_kl, graph_kl_rates, graph_rate_allocation, scm_covariances


def _two_node_setup():
    parents = torch.tensor([[False, False], [True, False]], dtype=torch.bool)
    weights = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
    alt_empty = torch.zeros((2, 2), dtype=torch.bool)
    alt_rev = torch.tensor([[False, True], [False, False]], dtype=torch.bool)
    alternatives = torch.stack([alt_empty, alt_rev], dim=0)
    sigma = torch.ones(2, dtype=torch.float64)
    targets = [(), (0,), (1,)]
    return weights, parents, alternatives, sigma, targets


def test_identity_oracle_286d():
    weights, parents, alternatives, sigma, targets = _two_node_setup()
    res = graph_kl_rates(weights, parents, alternatives, sigma, targets, phi="identity", kappa=1.0)
    expected = torch.tensor([[0.5, 0.5, 0.0], [0.25, 0.5, 0.0]], dtype=torch.float64)
    assert torch.allclose(res["rates"], expected, atol=1e-14, rtol=0.0)


def test_pooled_excess_286b_286d():
    weights, parents, alternatives, sigma, targets = _two_node_setup()
    res = graph_kl_rates(weights, parents, alternatives, sigma, targets, phi="identity", kappa=1.0)
    xi = torch.tensor([0.5, 0.0, 0.5], dtype=torch.float64)
    pooled, _ = _pooled_graph_kl(res["moments"], targets, sigma, xi)
    lin = float((res["rates"][1] @ xi).item())
    assert abs(float(pooled[1].item()) - 1.0 / 6.0) < 1e-14
    assert abs((float(pooled[1].item()) - lin) - 1.0 / 24.0) < 1e-14


def test_allocation_two_node_286d():
    weights, parents, alternatives, sigma, targets = _two_node_setup()
    res = graph_rate_allocation(weights, parents, alternatives, sigma, targets, phi="identity", kappa=1.0)
    assert res["value"] >= 0.5 - 1e-3
    assert float(res["weights"][1].item()) >= 0.99
    with pytest.raises(ValueError):
        graph_rate_allocation(weights, parents, parents.unsqueeze(0), sigma, targets)


def test_tanh_oracle_286d():
    weights, parents, alternatives, sigma, targets = _two_node_setup()
    gen = torch.Generator().manual_seed(286)
    res = graph_kl_rates(weights, parents, alternatives, sigma, targets, phi="tanh", kappa=1.0, draws=10**6, generator=gen)
    expected = torch.tensor([[0.1971472451989, 0.1971472451989, 0.0],
                             [0.06909627697101, 0.1971472451989, 0.0]], dtype=torch.float64)
    assert torch.allclose(res["rates"], expected, atol=3e-3, rtol=0.0)
    with pytest.raises(ValueError):
        graph_kl_rates(weights, parents, alternatives, sigma, targets, phi="tanh", draws=0)


def test_independent_gaussian_kl_lbfgs_oracle():
    gen = torch.Generator().manual_seed(42)
    q = 4
    parents = torch.tril(torch.ones((q, q), dtype=torch.bool), diagonal=-1)
    weights = torch.where(parents, torch.randn((q, q), dtype=torch.float64, generator=gen) * 0.6, torch.zeros((q, q), dtype=torch.float64))
    # Alternative with a descendant as parent (node 0 has parent 3; valid DAG: 3 -> 0 -> 1 -> 2)
    alt = torch.zeros((q, q), dtype=torch.bool)
    alt[0, 3] = alt[1, 0] = alt[2, 1] = True
    sigma = torch.tensor([0.8, 1.1, 0.9, 1.2], dtype=torch.float64)
    kappa = 1.3
    targets = [(), (1,), (0, 2)]
    res = graph_kl_rates(weights, parents, alt.unsqueeze(0), sigma, targets, phi="identity", kappa=kappa)
    covs_a = scm_covariances(weights, targets, sigma, s=kappa)
    eye = torch.eye(q, dtype=torch.float64)
    zero = torch.zeros(q, dtype=torch.float64)
    edge_idx = torch.nonzero(alt, as_tuple=False)
    for t_i, T in enumerate(targets):
        p_a = torch.distributions.MultivariateNormal(zero, covariance_matrix=covs_a[t_i])
        beta = torch.zeros(edge_idx.shape[0], dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([beta], lr=1.0, max_iter=200, line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=1e-15)
        def _closure():
            opt.zero_grad()
            B = torch.zeros((q, q), dtype=torch.float64)
            B[edge_idx[:, 0], edge_idx[:, 1]] = beta
            var = sigma.square().clone()
            if T:
                B[list(T)] = 0.0
                var[list(T)] = kappa * kappa
            inv = torch.linalg.solve(eye - B, eye)
            cov_b = inv @ (var[:, None] * inv.T)
            loss = torch.distributions.kl_divergence(p_a, torch.distributions.MultivariateNormal(zero, covariance_matrix=0.5 * (cov_b + cov_b.T)))
            loss.backward()
            return loss
        opt.step(_closure)
        kl_lbfgs = float(_closure().item())
        assert abs(float(res["rates"][0, t_i].item()) - kl_lbfgs) < 1e-8
