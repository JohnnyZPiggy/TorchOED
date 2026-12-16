"""Tests for causal Bayes-risk lower bound and convex allocation bound (P16 gate §282)."""
import torch

from torchoed.causal import (
    effect_bayes_risk, effect_risk_lower_bound, effect_risk_moments,
    risk_lower_bound_allocation, total_effect_gradient,
)


def _dag(q, edges, targets):
    p = torch.zeros((q, q), dtype=torch.bool)
    for u, v in edges:
        p[v, u] = True
    return p, torch.ones(q, dtype=torch.float64), targets


FIVE_NODE = (5, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (1, 4), (2, 3), (2, 4)], [(), (1,), (2,)])
CHAIN = (3, [(0, 1), (1, 2)], [(), (0,), (1,)])


def test_five_node_oracle_and_convex_bound():
    p, sigma, targets = _dag(*FIVE_NODE)
    m = effect_risk_moments(p, sigma, 1.0, targets, 0, 4)
    assert torch.allclose(m["A"], torch.tensor([0., 2., 2., 0., 3.], dtype=torch.float64), atol=1e-12, rtol=0.0)
    B_exp = torch.tensor([[0., 0., 0.], [2., 0., 2.], [7., 2., 0.], [0., 0., 0.], [38., 13., 6.]], dtype=torch.float64)
    assert torch.allclose(m["B"], B_exp, atol=1e-12, rtol=0.0)
    assert abs(effect_risk_lower_bound(p, sigma, 1.0, targets, torch.tensor([1, 0, 0]), 0, 4)["bound"] - 1.0) < 1e-12
    for N in (4, 8):
        res, exact = risk_lower_bound_allocation(p, sigma, 1.0, targets, N, 0, 4), 2.0 / (1.0 + N)
        assert res["lower"] <= exact + 1e-12 <= res["value"] + 2e-12
        assert res["gap"] <= 1e-6 and float(res["weights"][1].item()) <= 1e-6


def test_chain_all_allocations_and_convex_bound():
    p, sigma, targets = _dag(*CHAIN)
    for N in range(1, 5):
        for n0 in range(N + 1):
            for n1 in range(N - n0 + 1):
                n2 = N - n0 - n1
                lb = effect_risk_lower_bound(p, sigma, 1.0, targets, torch.tensor([n0, n1, n2]), 0, 2)["bound"]
                assert abs(lb - 1.0 / (1.0 + N - n2)) < 1e-12
    for N in (1, 2, 4, 8):
        res, exact = risk_lower_bound_allocation(p, sigma, 1.0, targets, N, 0, 2), 1.0 / (1.0 + N)
        assert res["lower"] <= exact + 1e-12 <= res["value"] + 2e-12 and res["gap"] <= 1e-6


def test_bound_validity_against_bayes_risk():
    for base, spec, dst, allocs in [(10, FIVE_NODE, 4, ([1, 0, 0], [2, 1, 1], [0, 2, 2])),
                                    (20, CHAIN, 2, ([2, 0, 0], [0, 2, 0], [1, 1, 2]))]:
        p, s, t = _dag(*spec)
        for i, cnt in enumerate(allocs):
            c = torch.tensor(cnt, dtype=torch.long)
            lb = effect_risk_lower_bound(p, s, 1.0, t, c, 0, dst)["bound"]
            mc = effect_bayes_risk(p, s, 1.0, t, c, 0, dst, draws=20_000, generator=torch.Generator().manual_seed(base + i))
            assert lb <= mc["value"] + 4.0 * mc["se"]


def test_A_independent_oracle_total_effect_gradient():
    p = torch.tril(torch.rand((5, 5), generator=torch.Generator().manual_seed(282)) < 0.65, diagonal=-1)
    sigma, n_edges, draws, eye5 = torch.tensor([0.5, 1.0, 1.5, 0.5, 1.0], dtype=torch.float64), int(p.sum().item()), 100_000, torch.eye(5, dtype=torch.float64)
    for idx, tau in enumerate((0.5, 1.0, 1.5)):
        A = effect_risk_moments(p, sigma, tau, [()], 0, 4)["A"]
        W = torch.zeros((draws, 5, 5), dtype=torch.float64)
        W[:, p] = torch.randn((draws, n_edges), generator=torch.Generator().manual_seed(2820 + idx), dtype=torch.float64) * tau
        _, c0 = total_effect_gradient(W[0], p, 0, 4)
        inv = torch.linalg.solve(eye5 - W, eye5.expand(draws, 5, 5))
        for j in range(5):
            pa = torch.nonzero(p[j], as_tuple=False).flatten()
            if len(pa) == 0:
                assert A[j].item() == 0.0
                continue
            cj = inv[:, 4, j].unsqueeze(-1) * inv[:, pa, 0]
            assert torch.allclose(cj[0], c0[j], atol=1e-12)
            sq = (cj * cj).sum(dim=-1)
            assert abs(float(A[j].item()) - float(sq.mean().item())) <= 4.0 * float(sq.std(unbiased=True).item() / (draws ** 0.5))
