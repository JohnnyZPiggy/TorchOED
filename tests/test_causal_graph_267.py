"""Tests for P16 gate §267: graph information bounds and certified graph_allocation."""

import math
import torch

from torchoed.causal import graph_allocation, graph_information_bounds, scm_covariances


def _oracle_267_covs() -> list[list[torch.Tensor]]:
    targets = [(), (0,), (1,)]
    B0 = torch.zeros((2, 2), dtype=torch.float64)
    B1 = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
    B2 = torch.tensor([[0.0, 0.5], [0.0, 0.0]], dtype=torch.float64)
    s01 = torch.ones(2, dtype=torch.float64)
    s2 = torch.tensor([1.0 / math.sqrt(2.0), math.sqrt(2.0)], dtype=torch.float64)
    return [scm_covariances(B0, targets, s01), scm_covariances(B1, targets, s01), scm_covariances(B2, targets, s2)]


def test_oracle_267c() -> None:
    covs = _oracle_267_covs()
    expected = [
        [((1, 0, 1), (1, 1, 2), (1, 1, 2)),
         ((1, 0, 1), (1, 1, 2), (1, 0, 2)),
         ((1, 0, 1), (1, 0, 1), (0.75, 0.5, 1))],
    ][0]
    for t in range(3):
        for k in range(3):
            a, b, d = expected[t][k]
            assert torch.allclose(covs[k][t], torch.tensor([[a, b], [b, d]], dtype=torch.float64), atol=1e-14, rtol=0.0)

    prior = torch.full((3,), 1.0 / 3.0, dtype=torch.float64)
    unif = graph_information_bounds(covs, prior, torch.full((3,), 10.0 / 3.0, dtype=torch.float64))
    assert abs(unif["lower"].item() - 0.39655775078642418485) < 1e-12
    assert abs(unif["upper"].item() - 1.00427716917410136000) < 1e-12

    c_exp = [
        (0.111571775657104878, 0.111571775657104878, 0.0),
        (0.111571775657104878, 0.0294457589140958636, 0.106521098827725016),
        (0.0, 0.0694671127508640765, 0.0694671127508640765),
    ]
    kl_exp = [
        (0.5, 0.5, 0.5, 0.0, 0.5, 0.0),
        (0.5, 0.0965735902799726547, 0.5, 0.346573590279972655, 0.153426409720027345, 0.653426409720027345),
        (0.0, 0.403426409720027345, 0.0, 0.403426409720027345, 0.221573590279972655, 0.221573590279972655),
    ]
    for t in range(3):
        e_t = torch.zeros(3, dtype=torch.float64)
        e_t[t] = 1.0
        b = graph_information_bounds(covs, prior, e_t)
        for (i, j), v in zip([(0, 1), (0, 2), (1, 2)], c_exp[t]):
            assert abs(b["chernoff"][i, j].item() - v) < 1e-14
        for (i, j), v in zip([(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)], kl_exp[t]):
            assert abs(b["kl"][i, j].item() - v) < 1e-14

    res = graph_allocation(covs, prior, n=10.0)
    a_star = 0.2466314231651582603076
    assert res["converged"] and res["gap"] <= 1e-10
    assert torch.allclose(res["weights"], torch.tensor([a_star, 1.0 - a_star, 0.0], dtype=torch.float64), atol=1e-7)
    assert abs(res["lower"] - 0.44662106722622543846) < 1e-12


def test_monte_carlo_oracle() -> None:
    targets = [(), (0,), (1,), (2,)]
    n_mc = 20_000
    for seed in (101, 102, 103):
        g = torch.Generator().manual_seed(seed)
        covs = []
        for _ in range(3):
            perm = torch.randperm(3, generator=g)
            B = torch.zeros((3, 3), dtype=torch.float64)
            for i in range(3):
                for j in range(i + 1, 3):
                    if torch.rand(1, generator=g).item() < 0.7:
                        B[perm[j], perm[i]] = torch.randn(1, generator=g, dtype=torch.float64).item()
            sigma = 0.5 + torch.rand(3, generator=g, dtype=torch.float64)
            covs.append(scm_covariances(B, targets, sigma))
        prior = torch.rand(3, generator=g, dtype=torch.float64) + 0.2
        prior = prior / prior.sum()
        counts = torch.randint(0, 3, (4,), generator=g).to(torch.float64)
        if counts.sum().item() == 0 or counts.sum().item() > 6:
            counts = torch.tensor([1.0, 2.0, 1.0, 1.0], dtype=torch.float64)
        b = graph_information_bounds(covs, prior, counts)

        dists = [[torch.distributions.MultivariateNormal(torch.zeros(3, dtype=torch.float64), covs[k][t]) for t in range(4)] for k in range(3)]
        ks = torch.multinomial(prior, n_mc, replacement=True, generator=g)
        log_p = torch.zeros((n_mc, 3), dtype=torch.float64)
        for t, c in enumerate(counts.to(torch.int64).tolist()):
            if c == 0:
                continue
            x = torch.empty((n_mc, c, 3), dtype=torch.float64)
            for k in range(3):
                m = ks == k
                if m.any():
                    L = torch.linalg.cholesky(covs[k][t])
                    z = torch.randn((int(m.sum().item()), c, 3), generator=g, dtype=torch.float64)
                    x[m] = z @ L.T
            for l in range(3):
                log_p[:, l] += dists[l][t].log_prob(x).sum(dim=1)
        log_mix = torch.logsumexp(log_p + prior.log()[None, :], dim=1)
        vals = log_p[torch.arange(n_mc), ks] - log_mix
        mi_hat, se = vals.mean().item(), vals.std(unbiased=True).item() / math.sqrt(n_mc)
        assert b["lower"].item() - 3.0 * se <= mi_hat <= b["upper"].item() + 3.0 * se


def test_merging_and_gradient() -> None:
    covs = _oracle_267_covs()
    prior = torch.tensor([0.2, 0.5, 0.3], dtype=torch.float64)
    counts = torch.tensor([2.0, 5.0, 3.0], dtype=torch.float64)
    b1 = graph_information_bounds(covs, prior, counts)
    b2 = graph_information_bounds(covs + [covs[1]], torch.tensor([0.2, 0.25, 0.3, 0.25], dtype=torch.float64), counts)
    assert abs(b1["lower"].item() - b2["lower"].item()) < 1e-12
    assert abs(b1["upper"].item() - b2["upper"].item()) < 1e-12

    res = graph_allocation(covs, prior, n=10.0, max_iter=1)
    xi, h = res["weights"], 1e-6
    g_fd = torch.empty(3, dtype=torch.float64)
    for t in range(3):
        e = torch.zeros(3, dtype=torch.float64)
        e[t] = h
        lp = graph_information_bounds(covs, prior, 10.0 * (xi + e))["lower"].item()
        lm = graph_information_bounds(covs, prior, 10.0 * (xi - e))["lower"].item()
        g_fd[t] = (lp - lm) / (2.0 * h)
    assert torch.norm(res["sensitivities"] - g_fd) / torch.norm(g_fd) < 1e-6
