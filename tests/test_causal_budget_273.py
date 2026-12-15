"""Oracle and enumeration tests for budgeted causal allocation and discrete graph information (§273)."""
import pytest, torch
from torchoed.causal import scm_covariances, scm_parent_covariances, total_effect_gradient
from torchoed.causal_budget import (
    budgeted_allocation, discrete_graph_information, effect_objective, graph_objective, parameter_objective,
)

D = torch.float64


def _enumerate_int(objective, costs: torch.Tensor, budget: float) -> tuple[float, tuple[int, ...]]:
    c, best = [float(x) for x in costs.tolist()], [-float("inf"), ()]
    def _rec(i: int, rem: float, cur: list[int]) -> None:
        if i == len(c):
            v = float(objective(torch.tensor(cur, dtype=D))[0])
            if v > best[0]:
                best[0], best[1] = v, tuple(cur)
            return
        for k in range(int(rem // c[i] + 1e-12) + 1):
            if k * c[i] <= rem + 1e-12:
                _rec(i + 1, rem - k * c[i], cur + [k])
    _rec(0, float(budget), [])
    return best[0], best[1]  # type: ignore[return-value]


def test_discrete_graph_information_oracle_273f() -> None:
    p_e = [torch.tensor([0.25, 0.25, 0.25, 0.25], dtype=D), torch.tensor([0.0, 0.0, 0.5, 0.5], dtype=D), torch.tensor([0.0, 0.5, 0.0, 0.5], dtype=D)]
    p_12 = [torch.tensor([0.375, 0.125, 0.125, 0.375], dtype=D), torch.tensor([0.0, 0.0, 0.25, 0.75], dtype=D), torch.tensor([0.0, 0.5, 0.0, 0.5], dtype=D)]
    p_21 = [torch.tensor([0.375, 0.125, 0.125, 0.375], dtype=D), torch.tensor([0.0, 0.0, 0.5, 0.5], dtype=D), torch.tensor([0.0, 0.25, 0.0, 0.75], dtype=D)]
    tables, prior = [p_e, p_12, p_21], torch.full((3,), 1.0 / 3.0, dtype=D)
    refs = [
        ((1, 0, 0), 0.03057501169562548178599290531, 1e-14), ((0, 1, 0), 0.02965009741195940312710580461, 1e-14),
        ((2, 0, 0), 0.05921451751926224611496691667, 1e-14), ((1, 1, 0), 0.05977963384214739665643750659, 1e-14),
        ((0, 2, 0), 0.05767000611238745425919273642, 1e-14), ((0, 1, 1), 0.05889151782819172726939705474, 1e-14),
        ((1, 1, 1), 0.08849877658782285032688051307, 1e-14), ((4, 3, 3), 0.26612895507887, 1e-13),
    ]
    for cnt, expected, tol in refs:
        assert abs(discrete_graph_information(tables, prior, torch.tensor(cnt, dtype=torch.int64)) - expected) <= tol


def test_budgeted_allocation_chain_oracle() -> None:
    B = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.5, 0.0]], dtype=D)
    parents, sigma, targets = B != 0.0, torch.tensor([1.0, 1.0, 0.5], dtype=D), [(), (0,), (1,), (2,)]
    costs = torch.tensor([1.0, 2.0, 3.0, 3.0], dtype=D)
    moments = scm_parent_covariances(B, parents, targets, sigma, s=3.0)
    Q = [c[:, None] * c[None, :] for c in total_effect_gradient(B, parents, 0, 2)[1]]
    covs = [scm_covariances(G, targets, sigma, s=3.0) for G in (B, B.T, torch.zeros_like(B))]
    prior = torch.full((3,), 1.0 / 3.0, dtype=D)
    rows = [
        (parameter_objective(moments, targets, sigma, tau=1.0), 6.0, 8.1279950558, (0, 3, 0, 0), 8.1279950558, 0.0),
        (effect_objective(moments, targets, sigma, Q, tau=1.0), 20.0, -0.0052410183, (0, 10, 0, 0), -0.0052410183, 0.0),
        (graph_objective(covs, prior), 6.0, 0.6742554908, (1, 1, 1, 0), 0.6476503488, 0.026605),
        (graph_objective(covs, prior), 20.0, 1.0705489441, (2, 0, 6, 0), 1.0691656364, 0.001383),
    ]
    for obj, C, rel_v, cnt, val, loss in rows:
        res = budgeted_allocation(obj, costs, C)
        assert res["converged"] and res["cost"] <= C + 1e-12 and tuple(res["counts"].tolist()) == cnt
        assert abs(res["relaxed_value"] - rel_v) <= 1e-9 and abs(res["value"] - val) <= 1e-9 and abs(res["loss"] - loss) <= 1e-6
    g_obj = graph_objective(covs, prior)
    r6 = budgeted_allocation(g_obj, costs, 6.0)
    best_v, best_k = _enumerate_int(g_obj, costs, 6.0)
    assert best_k == (0, 0, 2, 0) and abs(best_v - 0.6731229049) <= 1e-9 and best_v <= r6["value"] + r6["loss"] + 1e-9


def test_budgeted_allocation_random_enumeration_oracle() -> None:
    gen = torch.Generator().manual_seed(2730)
    for idx in range(20):
        q = int(torch.randint(2, 4, (1,), generator=gen).item())
        B = torch.tril(torch.randn((q, q), generator=gen, dtype=D), diagonal=-1)
        B[1, 0] = 0.8
        if q == 3:
            B[2, 1] = 0.6
        parents, sigma = B != 0.0, torch.rand((q,), generator=gen, dtype=D) * 0.8 + 0.4
        targets = [()] + [(j,) for j in range(q)]
        costs = torch.randint(1, 5, (len(targets),), generator=gen).to(D)
        C = float(costs.min().item() + int(torch.randint(2, 7, (1,), generator=gen).item()))
        moments = scm_parent_covariances(B, parents, targets, sigma, s=2.0)
        if idx % 3 == 0:
            obj = parameter_objective(moments, targets, sigma)
        elif idx % 3 == 1:
            obj = effect_objective(moments, targets, sigma, [c[:, None] * c[None, :] for c in total_effect_gradient(B, parents, 0, q - 1)[1]])
        else:
            obj = graph_objective([scm_covariances(G, targets, sigma, s=2.0) for G in (B, B.T, torch.zeros_like(B))], torch.full((3,), 1.0 / 3.0, dtype=D))
        res = budgeted_allocation(obj, costs, C)
        best_v, _ = _enumerate_int(obj, costs, C)
        assert res["cost"] <= C + 1e-12 and best_v <= res["value"] + res["loss"] + 1e-9


def test_causal_budget_validation_errors() -> None:
    dummy = lambda n: (0.0, torch.zeros_like(n))
    for bad_c, bad_b in [([0.0, 1.0], 2.0), ([-1.0, 1.0], 2.0), ([2.0, 3.0], 0.0), ([2.0, 3.0], 1.5)]:
        with pytest.raises(ValueError):
            budgeted_allocation(dummy, torch.tensor(bad_c, dtype=D), bad_b)
    p = torch.full((5,), 0.2, dtype=D)
    with pytest.raises(ValueError):
        discrete_graph_information([[p, p], [p, p]], torch.tensor([0.5, 0.5], dtype=D), torch.tensor([30, 30]))
