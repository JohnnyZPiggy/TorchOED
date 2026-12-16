"""Tests for exact node-factorised graph posterior with unknown weights (P16 gate §284)."""
import math
import torch
from torchoed.causal import graph_posterior


def _two_node_candidates() -> torch.Tensor:
    c = torch.zeros((3, 2, 2), dtype=torch.bool)
    c[1, 1, 0] = c[2, 0, 1] = True  # 0 -> 1, 1 -> 0
    return c


def test_section_284_oracle():
    X = torch.tensor([[1.0, 2.0], [1.0, 1.0], [0.5, -1.0]], dtype=torch.float64)
    out = graph_posterior(X, [(), (0,), (1,)], _two_node_candidates(), torch.ones(2, dtype=torch.float64), 1.0)
    c0 = -2.0 * math.log(2.0 * math.pi) - 25.0 / 8.0
    exp_lm = torch.tensor([c0, c0 + 1.5 - 0.5 * math.log(3.0), c0 + 3.0 / 16.0 - 0.5 * math.log(6.0)], dtype=torch.float64)
    exp_p = torch.tensor([0.24510129351111740396, 0.63420067324486663027, 0.12069803324401596577], dtype=torch.float64)
    assert torch.allclose(out["log_marginal"], exp_lm, atol=1e-12, rtol=0.0)
    assert torch.allclose(out["posterior"], exp_p, atol=1e-12, rtol=0.0)


def test_section_284_separation_b_i():
    X = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    lm = graph_posterior(X, [()], _two_node_candidates(), torch.ones(2, dtype=torch.float64), 1.0)["log_marginal"]
    assert math.isclose(float((lm[1] - lm[0]).item()), 1.0 - 0.5 * math.log(2.0), abs_tol=1e-12, rel_tol=0.0)
    assert math.isclose(float((lm[2] - lm[0]).item()), 0.4 - 0.5 * math.log(5.0), abs_tol=1e-12, rel_tol=0.0)


def test_graph_posterior_mvn_oracle():
    gen = torch.Generator().manual_seed(284)
    for phi in ("identity", "tanh"):
        for _ in range(20):
            q, K, n = 4, 3, 7
            X = torch.randn((n, q), generator=gen, dtype=torch.float64)
            sigma = 0.5 + torch.rand(q, generator=gen, dtype=torch.float64)
            tau = float(0.5 + torch.rand(1, generator=gen, dtype=torch.float64).item())
            targets = [(), (0,), (1,), (2, 3), (), (0, 2), (3,)]
            cands = torch.zeros((K, q, q), dtype=torch.bool)
            for k in range(K):
                perm = torch.randperm(q, generator=gen)
                for a in range(q):
                    for b in range(a + 1, q):
                        if float(torch.rand(1, generator=gen).item()) < 0.5:
                            cands[k, perm[b], perm[a]] = True
            got = graph_posterior(X, targets, cands, sigma, tau, phi=phi)["log_marginal"]
            Z = torch.tanh(X) if phi == "tanh" else X
            for k in range(K):
                ref = 0.0
                for j in range(q):
                    rows = [r for r, T in enumerate(targets) if j not in T]
                    if not rows:
                        continue
                    y = X[rows, j]
                    pa = torch.nonzero(cands[k, j], as_tuple=False).flatten()
                    if pa.numel() == 0:
                        ref += float(torch.distributions.Normal(0.0, sigma[j]).log_prob(y).sum().item())
                    else:
                        F = Z[rows][:, pa]
                        cov = (sigma[j] ** 2) * torch.eye(len(rows), dtype=torch.float64) + (tau ** 2) * (F @ F.T)
                        ref += float(torch.distributions.MultivariateNormal(torch.zeros_like(y), cov).log_prob(y).item())
                assert math.isclose(float(got[k].item()), ref, rel_tol=1e-10, abs_tol=1e-12)


def test_graph_posterior_zero_prior():
    X = torch.tensor([[1.0, 2.0], [1.0, 1.0], [0.5, -1.0]], dtype=torch.float64)
    prior = torch.tensor([0.3, 0.0, 0.7], dtype=torch.float64)
    p = graph_posterior(X, [(), (0,), (1,)], _two_node_candidates(), torch.ones(2, dtype=torch.float64), 1.0, prior=prior)["posterior"]
    assert float(p[1].item()) == 0.0
    assert math.isclose(float(p.sum().item()), 1.0, abs_tol=1e-15, rel_tol=0.0)
